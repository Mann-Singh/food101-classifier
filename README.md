# Food-101 Image Classification

A PyTorch-based image classification project comparing a
convolutional neural network trained from scratch with a
pretrained ResNet-18 transfer-learning model.

## Project Objectives

- Classify images across 20 selected Food-101 categories.
- Train a custom CNN from scratch.
- Train and fine-tune a pretrained ResNet-18.
- Compare both models using identical dataset splits.
- Evaluate accuracy, macro-F1, confusion matrices,
  learning curves, and representative prediction errors.

## Dataset

Food-101 contains 101,000 images across 101 food categories.

This project uses a subset of 20 categories containing
20,000 images.

Dataset:
https://www.kaggle.com/datasets/dansbecker/food-101

The dataset is obtained automatically using torchvision.

### Dataset Split

| Split | Images |
|-------|--------|
| Training | 12,000 |
| Validation | 3,000 |
| Testing | 5,000 |

Both models will use identical stratified dataset splits.

## Installation

Python 3.11 is recommended.

```bash
git clone <repository-url>
cd food101-classifier

conda create -n food101 python=3.11 -y
conda activate food101

pip install -r requirements.txt
```

## Dataset Download

```bash
python main.py
```

## Hardware Support

- NVIDIA CUDA
- Apple Silicon MPS
- CPU

## Training

Training instructions will be added once the training
pipeline is implemented.

## Evaluation

Both models will be evaluated using:

- Test accuracy
- Macro-F1 score
- Confusion matrices
- Training and validation learning curves
- Representative misclassified images

## Results

Experiments are currently in progress.

## Individual Contributions

### Manjot Singh
- Dataset preparation and preprocessing
- Custom CNN architecture
- Shared training pipeline
- CNN experiments and analysis

### Nicholas Chang
- ResNet-18 architecture and fine-tuning
- Evaluation pipeline
- Experimental visualizations
- ResNet experiments and analysis
