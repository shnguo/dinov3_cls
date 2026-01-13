import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2,4,5,6,7'
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group,all_reduce, ReduceOp
from torchvision import datasets
from PIL import Image
import trackio
# Hugging Face
from transformers import DINOv3ViTModel, AutoImageProcessor

from dino_backbone_v2 import DINOv3FineGrained

class HFImageFolder(Dataset):
    """Wraps standard ImageFolder to apply HuggingFace Processor, supporting two-tiered structure"""
    def __init__(self, root_dir, processor):
        self.processor = processor
        self.samples = []
        
        # Categories (e.g., positive, negative) are the first-level directories
        self.classes = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
        for cls_name in self.classes:
            cls_dir = os.path.join(root_dir, cls_name)
            # Walk through all subdirectories to find images
            for root, _, files in os.walk(cls_dir):
                for file in files:
                    if file.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                        self.samples.append((os.path.join(root, file), self.class_to_idx[cls_name]))
        
        if not self.samples:
            raise RuntimeError(f"Found 0 images in subfolders of {root_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            image = Image.open(path).convert("RGB")
            inputs = self.processor(images=image, return_tensors="pt")
            pixel_values = inputs['pixel_values'].squeeze(0)
            return pixel_values, label
        except Exception as e:
            # If an image fails to load, try the next one
            return self.__getitem__((idx + 1) % len(self.samples))

###############################################################################
# 3. DDP Setup Helpers
###############################################################################
def ddp_setup():
    init_process_group(backend="nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

def cleanup():
    destroy_process_group()

def reduce_value(value, device):
    """Averages a value across all DDP processes."""
    tensor_val = torch.tensor(value, device=device)
    all_reduce(tensor_val, op=ReduceOp.SUM)
    return tensor_val.item() / int(os.environ["WORLD_SIZE"])


###############################################################################
# 4. Evaluation Function
###############################################################################
def evaluate(model, loader, loss_func, device):
    model.eval()
    loss_func.eval()
    total_loss = 0.0
    total_samples = 0
    
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            
            with torch.amp.autocast('cuda'):
                logits = model(imgs)
                loss = loss_func(logits, labels)
            
            # Weighted sum for accurate average later
            batch_size = imgs.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

    return total_loss, total_samples



###############################################################################
# 5. Main Training Loop
###############################################################################
def main(args):
    ddp_setup()
    
    local_rank = int(os.environ["LOCAL_RANK"])
    global_rank = int(os.environ["RANK"])
    device = torch.device(f"cuda:{local_rank}")

    # --- Trackio Init (Rank 0 only) ---
    if global_rank == 0:
        print(f"[INFO] Initializing Trackio...")
        trackio.init(project="dinov3-cls-training", config=vars(args))

    # --- A. Data Preparation & Splitting ---
    processor = AutoImageProcessor.from_pretrained(args.model_name)
    processor.size = {"height": 512, "width": 512}
    
    # Load full dataset
    full_dataset = HFImageFolder(args.data_path, processor)
    
    # Split into Train (80%) and Test (20%)
    train_size = int(0.8 * len(full_dataset))
    test_size = len(full_dataset) - train_size
    generator = torch.Generator().manual_seed(42)
    train_dataset, test_dataset = random_split(full_dataset, [train_size, test_size], generator=generator)
    
    # Helper to access classes from the underlying dataset
    # (random_split wraps the dataset, so we access .dataset.classes)
    num_classes = len(full_dataset.classes)

    if global_rank == 0:
        print(f"[INFO] Data Split: {train_size} Train | {test_size} Test")
        print(f"[INFO] Classes: {num_classes}")

    # Samplers
    train_sampler = DistributedSampler(train_dataset, shuffle=True)
    test_sampler = DistributedSampler(test_dataset, shuffle=False)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, pin_memory=True,
        sampler=train_sampler, num_workers=32
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, pin_memory=True,
        sampler=test_sampler, num_workers=32
    )

    # --- B. Model Setup ---
    model = DINOv3FineGrained(
        model_name=args.model_name, 
        num_classes=num_classes,
    ).to(device)
    
    model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    # --- C. Loss Function ---
    loss_func = nn.CrossEntropyLoss().to(device)

    backbone_params = model.module.backbone.parameters()
    
    # Get head parameters (The GeM and Linear layers)
    # Since we wrapped the model in DDP, we access attributes via model.module
    head_params = list(model.module.pooling.parameters()) + list(model.module.head.parameters())
    
    optimizer = optim.AdamW([
        # Group 0: Backbone (Low LR)
        # Even though it is frozen initially, setting the LR here ensures that
        # when it unfreezes at Epoch 10, it immediately uses this safe, low LR.
        {'params': backbone_params, 'lr': args.lr_backbone},
        
        # Group 1: Head (High LR)
        {'params': head_params, 'lr': args.lr_head},
    ], weight_decay=1e-4)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.1, patience=6
    )
    
    scaler = torch.amp.GradScaler('cuda')

    # --- Initialize state variables ---
    start_epoch = 0
    best_test_loss = float('inf')
    epochs_no_improve = 0

    # --- Resume from best_dino_v2.pth if exists ---
    if os.path.exists("best_dino_v2.pth"):
        if global_rank == 0:
            print("[INFO] Found best_dino_v2.pth. Resuming training...")
        checkpoint = torch.load("best_dino_v2.pth", map_location=device)
        
        # Load Model & Loss
        model.module.load_state_dict(checkpoint['model_state'])
        loss_func.load_state_dict(checkpoint['loss_state'])
        
        # Load Optimizer & Scheduler
        if 'optimizer' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
        
        if 'scheduler' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler'])
            
        # Restore training state
        start_epoch = checkpoint.get('epoch', -1) + 1
        best_test_loss = checkpoint.get('best_loss', float('inf'))
        
        if global_rank == 0:
            print(f"[INFO] Resumed from Epoch {start_epoch-1} with Best Loss {best_test_loss:.4f}")

    # --- Setup Backbone Freezing based on current epoch ---
    if start_epoch < 10:
        if global_rank == 0:
            print(f"[INFO] Current Epoch {start_epoch} < 10. Freezing backbone...")
        for param in model.module.backbone.parameters():
            param.requires_grad = False
    else:
        if global_rank == 0:
            print(f"[INFO] Current Epoch {start_epoch} >= 10. Backbone is Unfrozen.")
        for param in model.module.backbone.parameters():
            param.requires_grad = True

    # --- E. Training Loop ---
    for epoch in range(start_epoch, args.epochs):
        # --- Staged Training Logic ---
        # Epoch 0-9: Backbone is frozen.
        # Epoch 10+: Unfreeze backbone.
        if epoch == 10:
            if global_rank == 0:
                print(f"\n[INFO] Epoch {epoch}: Unfreezing Backbone for fine-tuning...")
            
            # Unfreeze backbone parameters
            for param in model.module.backbone.parameters():
                param.requires_grad = True

        model.train()
        loss_func.train()
        train_sampler.set_epoch(epoch)
        
        running_loss = 0.0
        
        for batch_idx, (imgs, labels) in enumerate(train_loader):
            imgs = imgs.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            with torch.amp.autocast('cuda'):
                logits = model(imgs)
                loss = loss_func(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            running_loss += loss.item()

            if global_rank == 0 and batch_idx % 10 == 0:
                print(f"Epoch [{epoch+1}/{args.epochs}] Batch {batch_idx} Train Loss: {loss.item():.4f}")
                trackio.log({"train/batch_loss": loss.item()})

        # --- F. Validation & Saving ---
        # 1. Calculate average train loss for the epoch
        epoch_train_loss = running_loss / len(train_loader)
        
        # 2. Evaluate on Test Set
        local_val_loss, local_val_samples = evaluate(model, test_loader, loss_func, device)
        
        # Gather metrics from all GPUs
        # Sum loss and samples across all ranks to get global average
        global_val_loss_tensor = torch.tensor([local_val_loss, local_val_samples], device=device)
        all_reduce(global_val_loss_tensor, op=ReduceOp.SUM)
        
        final_val_loss = global_val_loss_tensor[0].item() / global_val_loss_tensor[1].item()

        if global_rank == 0:
            print(f"--> End of Epoch {epoch+1}")
            print(f"    Train Loss: {epoch_train_loss:.4f} | Test Loss: {final_val_loss:.4f}")
            
            # Trackio Logging
            trackio.log({
                "epoch": epoch + 1,
                "train/loss": epoch_train_loss,
                "test/loss": final_val_loss
            })

        # Early Stopping Logic (Executed on all ranks to ensure synchronization)
        if final_val_loss < best_test_loss:
            best_test_loss = final_val_loss
            epochs_no_improve = 0
            
            if global_rank == 0:
                print(f"    [+] New Best Model (Loss: {best_test_loss:.4f}). Saving...")
                torch.save({
                    'epoch': epoch,
                    'model_state': model.module.state_dict(),
                    'loss_state': loss_func.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'best_loss': best_test_loss,
                    'config': vars(args)
                }, "best_dino_v2.pth")
        else:
            epochs_no_improve += 1
            if global_rank == 0:
                print(f"    [.] Loss did not improve (Best: {best_test_loss:.4f}). Patience: {epochs_no_improve}/10")

        if epochs_no_improve >= 10:
            if global_rank == 0:
                print(f"Early stopping triggered after {epochs_no_improve} epochs without improvement.")
            break
        scheduler.step(final_val_loss)
    cleanup()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="SKU_JOJO_1225_color", help="Path to ImageFolder structure")
    parser.add_argument("--model_name", type=str, default="/data2/ethan/dinov3_cls/hf_models/dinov3-vitl16-pretrain-lvd1689m")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size PER GPU")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate for Model/ArcFace")
    parser.add_argument("--lr_head", type=float, default=1e-4, help="LR for Head and ArcFace")
    parser.add_argument("--lr_backbone", type=float, default=1e-5, help="LR for DINO Backbone")
    parser.add_argument("--embedding_size", type=int, default=512)
    
    args = parser.parse_args()
    
    # Environment variables set by torchrun
    if "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = "0"
        os.environ["RANK"] = "0"
        os.environ["WORLD_SIZE"] = "1"
        
    main(args)