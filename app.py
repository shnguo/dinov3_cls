import gradio as gr
import torch
import torch.nn.functional as F
import numpy as np
import cv2
import os
import sys
from PIL import Image
from transformers import AutoImageProcessor

# Add current directory to sys.path to ensure local imports work
sys.path.append(os.getcwd())
try:
    from dino_backbone_v2 import DINOv3FineGrained
except ImportError:
    # Fallback for when running in a different context
    sys.path.append("/data2/ethan/dinov3_cls")
    from dino_backbone_v2 import DINOv3FineGrained

# Configuration
os.environ['CUDA_VISIBLE_DEVICES'] = '3'
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "best_dino_v2.pth"
CLASSES = ['Negative', 'Positive'] 

print(f"Running on {DEVICE}")

def load_dino_model(model_path, device):
    """
    Loads the trained DINOv3 classifier.
    """
    if not os.path.exists(model_path):
        print(f"Error: Model path {model_path} not found.")
        return None, None

    print(f"Loading checkpoint from {model_path}...")
    checkpoint = torch.load(model_path, map_location=device)
    
    config = checkpoint.get('config', {})
    default_model_path = "/data2/ethan/dinov3_cls/hf_models/dinov3-vitl16-pretrain-lvd1689m"
    model_name = config.get('model_name', default_model_path)
    
    print(f"Initializing model with backbone: {model_name}")
    num_classes = len(CLASSES)
    
    try:
        model = DINOv3FineGrained(model_name, num_classes=num_classes)
    except Exception as e:
        print(f"Error initializing DINOv3FineGrained: {e}")
        raise e

    # Load state dict
    state_dict = checkpoint['model_state']
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
            
    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()

    print("Initializing image processor...")
    try:
        processor = AutoImageProcessor.from_pretrained(model_name)
    except Exception as e:
        print(f"Could not load processor from {model_name}, trying default.")
        processor = AutoImageProcessor.from_pretrained(default_model_path)

    # Force 512x512 as per training script
    processor.size = {"height": 512, "width": 512}
    
    return model, processor

# Initialize models globally
print("Initializing DINOv3 System...")
model, processor = load_dino_model(MODEL_PATH, DEVICE)

def generate_attention_overlay(attn_weights, original_image):
    """
    Generates the attention overlay image.
    attn_weights: [Batch, Num_Heads, 1, Num_Patches]
    original_image: PIL Image
    """
    # Remove batch dimension (assuming batch size 1)
    attn = attn_weights.squeeze(0) # [Num_Heads, 1, Num_Patches]
    
    # Average over heads -> [1, Num_Patches]
    attn = attn.mean(dim=0) 
    
    # Remove the query token dimension -> [Num_Patches]
    attn = attn.squeeze(0)
    
    num_patches = attn.shape[0]
    grid_size = int(np.sqrt(num_patches))
    
    if grid_size * grid_size != num_patches:
        return np.array(original_image) # Return original if shape mismatch

    # Reshape to 2D grid
    attn_grid = attn.view(grid_size, grid_size).detach().cpu().numpy()
    
    # Normalize
    attn_grid = (attn_grid - attn_grid.min()) / (attn_grid.max() - attn_grid.min() + 1e-8)
    
    # Resize to original image size
    w, h = original_image.size
    attn_resized = cv2.resize(attn_grid, (w, h))
    
    # Create heatmap
    heatmap_uint8 = np.uint8(255 * attn_resized)
    heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # Overlay: 0.6 Original + 0.4 Heatmap
    original_np = np.array(original_image)
    overlay = cv2.addWeighted(original_np, 0.6, heatmap, 0.4, 0)
    
    return overlay

def predict(image_path):
    if image_path is None:
        return None, "Please upload an image."
    
    if model is None or processor is None:
        return None, "Model not loaded."

    try:
        # Load and process image
        image = Image.open(image_path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt")
        pixel_values = inputs['pixel_values'].to(DEVICE)
        
        with torch.no_grad():
            with torch.amp.autocast('cuda') if torch.cuda.is_available() else torch.autocast('cpu'):
                logits, attn_weights = model(pixel_values, return_attention=True)
                
                probs = F.softmax(logits, dim=1)
                pred_idx = torch.argmax(probs, dim=1).item()
                pred_class = CLASSES[pred_idx]
                confidence = probs[0, pred_idx].item()
        
        # Generate Result String
        result_text = pred_class

        # Generate Overlay
        overlay_img = generate_attention_overlay(attn_weights, image)
        
        return overlay_img, result_text

    except Exception as e:
        return None, f"Error during inference: {str(e)}"

def get_filename(path):
    return os.path.basename(path) if path else None

# Gradio Interface
if __name__ == "__main__":
    description = """
    Upload an image to visualize the DINOv3 Attention Map and predict the class.
    """
    
    with gr.Blocks(title="DINOv3 Attention Visualizer") as demo:
        gr.Markdown("# DINOv3 Attention & Classification Demo")
        gr.Markdown(description)
        
        with gr.Row():
            with gr.Column():
                img_input = gr.Image(type="filepath", label="Input Image")
                name_input = gr.Textbox(label="Filename", interactive=False)
            
            with gr.Column():
                img_output = gr.Image(label="Attention Overlay")
                text_output = gr.Textbox(label="Prediction Results")
        
        btn = gr.Button("Analyze Image", variant="primary")
        
        # Event listeners
        img_input.change(fn=get_filename, inputs=img_input, outputs=name_input)
        
        btn.click(
            fn=predict,
            inputs=[img_input],
            outputs=[img_output, text_output]
        )
        
        # Examples
        # Dynamically find examples if possible
        example_dir = "SKU_JOJO_tst"
        example_files = []
        if os.path.exists(example_dir):
            all_files = os.listdir(example_dir)
            # Filter for images
            images = [f for f in all_files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            # Take top 3
            example_files = [os.path.join(example_dir, f) for f in images[:3]]
            
        if example_files:
             gr.Examples(examples=example_files, inputs=[img_input])

    demo.launch(server_name="0.0.0.0", share=True)
