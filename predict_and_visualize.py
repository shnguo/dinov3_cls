import os
os.environ['CUDA_VISIBLE_DEVICES'] = '3'
import argparse
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import cv2
from transformers import AutoImageProcessor

# Import the model definition from the existing file
from dino_backbone_v2 import DINOv3FineGrained

def get_args():
    parser = argparse.ArgumentParser(description="Predict class and visualize attention using DINOv3 model")
    parser.add_argument("image_path", type=str, help="Path to the input image or directory of images")
    parser.add_argument("--checkpoint", type=str, default="best_dino_v2.pth", help="Path to model checkpoint")
    parser.add_argument("--data_dir", type=str, default="SKU_JOJO_1225_color", help="Path to training data directory (to infer class names)")
    parser.add_argument("--output", type=str, default=None, help="Path to save the attention map image")
    return parser.parse_args()

def load_classes(data_dir):
    """
    Replicate the logic from HFImageFolder in training script to get class mapping.
    Classes are sorted directory names.
    """
    if not os.path.exists(data_dir):
        print(f"[Warning] Data directory '{data_dir}' not found. Using default classes ['Negative', 'Positive'].")
        return ['Negative', 'Positive']
        
    classes = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    if not classes:
        print(f"[Warning] No subdirectories found in '{data_dir}'. Using default classes.")
        return ['Negative', 'Positive']
        
    return classes

def load_model_and_processor(checkpoint_path, num_classes, device):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")

    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Retrieve model_name from config if available
    config = checkpoint.get('config', {})
    # Default to the path seen in the file system if not in config
    default_model_path = "/data2/ethan/dinov3_cls/hf_models/dinov3-vitl16-pretrain-lvd1689m"
    model_name = config.get('model_name', default_model_path)
    
    print(f"Initializing model with backbone: {model_name}")
    print(f"Number of classes: {num_classes}")
    
    # Initialize model
    model = DINOv3FineGrained(model_name, num_classes=num_classes)
    
    # Load state dict
    state_dict = checkpoint['model_state']
    # The checkpoint state_dict has 'module.' prefix because it was saved from DDP
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
            
    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()
    
    # Initialize processor
    print("Initializing image processor...")
    try:
        processor = AutoImageProcessor.from_pretrained(model_name)
    except Exception as e:
        print(f"Could not load processor from {model_name}, trying default from config or local path.")
        processor = AutoImageProcessor.from_pretrained(default_model_path)

    # IMPORTANT: The training script explicitly set size to 512x512
    # We must replicate this to match the training data distribution/resolution
    processor.size = {"height": 512, "width": 512}
    
    return model, processor

def process_image(image_path, processor, device):
    image = Image.open(image_path).convert("RGB")
    
    # The processor handles resizing (to 512x512 based on our override) and normalization
    inputs = processor(images=image, return_tensors="pt")
    pixel_values = inputs['pixel_values'].to(device)
    return pixel_values, image

def visualize_attention(attn_weights, original_image, save_path):
    """
    attn_weights: [Batch, Num_Heads, 1, Num_Patches]
    """
    # Remove batch dimension (assuming batch size 1)
    # Shape: [Num_Heads, 1, Num_Patches]
    attn = attn_weights.squeeze(0)
    
    # Average over heads -> [1, Num_Patches]
    attn = attn.mean(dim=0) 
    
    # Remove the query token dimension -> [Num_Patches]
    attn = attn.squeeze(0)
    
    num_patches = attn.shape[0]
    grid_size = int(np.sqrt(num_patches))
    
    if grid_size * grid_size != num_patches:
        print(f"[Error] Number of patches ({num_patches}) is not a perfect square. Cannot visualize attention grid.")
        return

    # Reshape to 2D grid
    attn_grid = attn.view(grid_size, grid_size).detach().cpu().numpy()
    
    # Normalize the attention map for visualization
    attn_grid = (attn_grid - attn_grid.min()) / (attn_grid.max() - attn_grid.min() + 1e-8)
    
    # Resize attention map to match original image size
    w, h = original_image.size
    attn_resized = cv2.resize(attn_grid, (w, h))
    
    # Create heatmap
    # Convert to 0-255 uint8
    heatmap_uint8 = np.uint8(255 * attn_resized)
    # Apply colormap (Jet is common for heatmaps)
    heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    # Convert BGR to RGB (OpenCV uses BGR)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # Overlay heatmap on original image
    original_np = np.array(original_image)
    
    # Weighted add: 0.6 * Original + 0.4 * Heatmap
    overlay = cv2.addWeighted(original_np, 0.6, heatmap, 0.4, 0)
    
    # Plotting
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 3, 1)
    plt.imshow(original_image)
    plt.title("Original Image")
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(heatmap)
    plt.title("Attention Heatmap")
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(overlay)
    plt.title("Overlay")
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Attention map saved to: {save_path}")
    plt.close()

def main():
    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Determine classes
    classes = load_classes(args.data_dir)
    print(f"Classes found: {classes}")
    
    # 2. Load Model
    model, processor = load_model_and_processor(args.checkpoint, len(classes), device)
    
    # 3. Determine images to process
    image_paths = []
    if os.path.isdir(args.image_path):
        valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp', '.JPG', '.JPEG', '.PNG')
        for root, dirs, files in os.walk(args.image_path):
            for file in files:
                if file.endswith(valid_extensions):
                    image_paths.append(os.path.join(root, file))
        image_paths.sort()
        print(f"Found {len(image_paths)} images in directory '{args.image_path}'.")
    else:
        image_paths = [args.image_path]
        
    if not image_paths:
        print("No images found.")
        return

    # 4. Process Loop
    for img_path in image_paths:
        print(f"\nProcessing image: {img_path}")
        try:
            pixel_values, original_image = process_image(img_path, processor, device)
        except Exception as e:
            print(f"Error reading {img_path}: {e}")
            continue
    
        # Inference
        with torch.no_grad():
            with torch.amp.autocast('cuda') if torch.cuda.is_available() else torch.autocast('cpu'):
                # forward returns (logits, attn_weights) when return_attention=True
                logits, attn_weights = model(pixel_values, return_attention=True)
                
                probs = F.softmax(logits, dim=1)
                pred_idx = torch.argmax(probs, dim=1).item()
                pred_class = classes[pred_idx]
                confidence = probs[0, pred_idx].item()
                
                print("--------------------------------------------------")
                print(f"Image           : {os.path.basename(img_path)}")
                print(f"Predicted Class : {pred_class}")
                print(f"Confidence      : {confidence:.4f}")
                print("--------------------------------------------------")
                
                # Print all class probabilities
                for i, cls in enumerate(classes):
                    print(f"{cls:<15}: {probs[0, i].item():.4f}")

        # 5. Visualize Attention
        base_name = os.path.basename(img_path)
        name, ext = os.path.splitext(base_name)
        
        if args.output:
            # If explicit output path given
            if len(image_paths) == 1 and not os.path.isdir(args.output):
                 # Single file mode, use explicit path
                 save_path = args.output
            else:
                 # Batch mode or output is dir -> treat args.output as directory
                 if not os.path.exists(args.output):
                     os.makedirs(args.output, exist_ok=True)
                 save_path = os.path.join(args.output, f"attn_{name}.jpg")
        else:
            # Default name based on input image
            save_path = f"attn_{name}.jpg"
            
        visualize_attention(attn_weights, original_image, save_path)

if __name__ == "__main__":
    main()
