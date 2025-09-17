# Pneumonia Classifier from Chest X-rays

This project implements a deep learning-based classifier to detect pneumonia from chest X-ray images. It explores and compares various modern neural network architectures for this binary classification task (PNEUMONIA vs. NORMAL).

## Features

- **Multiple Architectures**: Implements several state-of-the-art models:
  - Vision Transformer (ViT)
  - Swin Transformer
  - EfficientNetV2
  - MLP-Mixer
  - ResNet50 with CBAM and FPN enhancements
- **Comparative Analysis**: Includes scripts for comparative studies (`train_com.py`) and ablation studies (`train_ablation.py`) to evaluate different architectural components.
- **Rich Evaluation**: Automatically calculates and saves key metrics (Accuracy, Precision, Recall, F1-Score, AUC) and generates visualizations:
  - Confusion Matrix
  - ROC Curve
  - Loss Curves
- **ONNX Export**: Supports exporting trained models to the ONNX format for efficient inference and deployment.

## Project Structure

```
pneumonia_classifier/
├── data/                 # Contains the dataset (not tracked by Git)
├── results/              # Saved metrics (JSON) and plots (PNG)
├── src/                  # All source code
│   ├── dataset.py        # Dataloaders and augmentations
│   ├── models.py         # ResNet50-based models and ablation models
│   ├── model_*.py        # Implementations of other architectures
│   ├── train.py          # Main training script
│   ├── train_com.py      # Training script for model comparison
│   ├── train_ablation.py # Training script for ablation studies
│   ├── evaluate.py       # Evaluation script
│   ├── export_onnx.py    # ONNX export script
│   └── utils.py          # Utility functions (e.g., plotting, metrics)
├── checkpoints/          # Saved model weights (not tracked by Git)
├── requirements.txt      # Project dependencies
└── README.md             # This file
```

## Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/Orange812/pneumonia_classifier.git
    cd pneumonia_classifier
    ```

2.  **Install dependencies:**
    It is recommended to use a virtual environment (e.g., venv or conda).
    ```bash
    pip install -r requirements.txt
    ```

3.  **Prepare the dataset:**
    This project uses the "Chest X-Ray Images (Pneumonia)" dataset. You can download it from Kaggle:
    [https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

    After downloading, extract the `chest_xray` directory and place it inside the `data/` directory. The final structure should be `data/chest_xray/train`, `data/chest_xray/test`, etc.

## Usage

### Training

The project provides several scripts for training.

-   **Train the main ResNet50-based model:**
    ```bash
    python src/train.py --model advanced_resnet50_fpn --epochs 25 --batch_size 32
    ```

-   **Run a comparison of different models:**
    ```bash
    python src/train_com.py --epochs 15 --batch_size 32
    ```

-   **Run an ablation study:**
    ```bash
    python src/train_ablation.py --group_name "Baseline_Model" --epochs 20
    ```
    *   `--group_name` can be one of `Group1_Full_Model`, `Group2_Ablate_FPN`, `Group3_Ablate_CBAM`, `Group4_Ablate_DropPath`, `Group5_Baseline_Model`.

### Evaluation

To evaluate a trained model, use the `evaluate.py` script. You need to specify the path to the saved model checkpoint.

```bash
python src/evaluate.py --checkpoint_path "checkpoints/best_model.pth"
```

### Export to ONNX

You can convert a trained model to the ONNX format.

```bash
python src/export_onnx.py --checkpoint_path "checkpoints/Group1_Full_Model_best.pth" --model_type "with_fpn_cbam" --output_path "onnx_models/model.onnx"
```

## Results

All training and evaluation results, including metrics in `.json` files and plots in `.png` format, are saved in the `results/` directory.
