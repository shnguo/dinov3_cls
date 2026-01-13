# DINOv3 Fine-Grained Classification

This project implements a fine-grained image classification system using the **DINOv3** vision transformer backbone. It supports multi-GPU training via Distributed Data Parallel (DDP) and includes tools for inference and attention map visualization.

## Features

- **Model Architecture**: Uses a DINOv3 backbone (default: `dinov3-vitl16`) with a custom **Attention Pooling** head to aggregate spatial patch tokens effectively.
- **Training Strategy**: Implements a two-stage training process:
    1.  **Warm-up**: Backbone is frozen for the first 10 epochs; only the head is trained.
    2.  **Fine-tuning**: Backbone is unfrozen, and the entire model is fine-tuned.
- **Distributed Training**: Fully integrated with PyTorch `DistributedDataParallel` (DDP) for efficient multi-GPU training.
- **Visualization**: Includes a script to predict classes and visualize the model's attention (heatmaps) to understand which parts of the image the model focuses on.
- **CurricularFace** (Optional/Code-referenced): The codebase includes a `CurricularFace` module in the backbone definition, though the main training script currently uses standard CrossEntropyLoss.

## Installation

Ensure you have Python 3.11+ installed. Install dependencies via `pip` or `uv`:

```bash
pip install -r requirements.txt
# OR if using the provided pyproject.toml directly with a tool like uv
uv sync
```

**Key Dependencies:**
- `torch`, `torchvision` (CUDA support recommended)
- `transformers`
- `pillow`
- `opencv-python-headless`
- `matplotlib`
- `trackio` (for experiment logging)

## Data Preparation

Organize your dataset in a standard ImageFolder structure:

```text
/path/to/dataset/
    ├── class_A/
    │   ├── image_01.jpg
    │   ├── image_02.png
    │   └── ...
    ├── class_B/
    │   ├── image_01.jpg
    │   └── ...
    └── ...
```

The training script automatically splits this data into **Train (80%)** and **Test (20%)** sets.

## Training

Use `torchrun` to launch the distributed training script. This example uses all available GPUs.

```bash
# Run on a single node with all GPUs
torchrun --nproc_per_node=8 dino_train_ddp_v2.py \
    --data_path "SKU_JOJO_1225_color" \
    --epochs 200 \
    --batch_size 8 \
    --lr 1e-4
```

### Arguments

- `--data_path`: Path to your dataset directory.
- `--model_name`: Hugging Face model path or name (default: local path `/data2/ethan/dinov3_cls/hf_models/...`).
- `--epochs`: Total number of training epochs (default: 200).
- `--batch_size`: Batch size **per GPU** (default: 8).
- `--lr`: Base learning rate (default: 1e-4).
- `--lr_backbone`: Learning rate for the DINO backbone (usually lower, default: 1e-5).
- `--lr_head`: Learning rate for the classification head (default: 1e-4).

The script automatically handles:
- **Resuming**: If `best_dino_v2.pth` exists, it resumes training from that checkpoint.
- **Logging**: Uses `trackio` for experiment tracking (Rank 0).
- **Early Stopping**: Stops if validation loss doesn't improve for 10 epochs.

## Inference & Visualization

To predict the class of an image (or a directory of images) and visualize the attention map:

```bash
python predict_and_visualize.py /path/to/image.jpg --checkpoint best_dino_v2.pth
```

### Arguments

- `image_path`: Path to a single image or a directory of images.
- `--checkpoint`: Path to the trained model checkpoint (default: `best_dino_v2.pth`).
- `--data_dir`: Path to the training dataset directory (used to infer class names from folder names).
- `--output`: (Optional) Directory to save the attention heatmap images.

### Output
The script prints the predicted class, confidence score, and probabilities for all classes. It also saves an image `attn_<filename>.jpg` showing:
1. Original Image
2. Attention Heatmap
3. Overlay

## Gradio Web Demo

For an interactive experience, you can run the Gradio web app:

```bash
python app.py
```

This launches a local web server (default port 7860) where you can:
- Upload images via the browser.
- View the **Attention Map Overlay** in real-time.
- See the classification prediction.

## File Structure

- `dino_train_ddp_v2.py`: Main training script (DDP enabled).
- `dino_backbone_v2.py`: Model definition (`DINOv3FineGrained`, `AttentionPooling`, `GeM`, `CurricularFace`).
- `predict_and_visualize.py`: Inference script for predictions and attention visualization.
- `app.py`: Gradio web application for interactive inference and visualization.
- `pyproject.toml`: Project configuration and dependencies.
