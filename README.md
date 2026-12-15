# Food-101 Image Classification

A PyTorch-based image classification project comparing a
convolutional neural network trained from scratch with a
pretrained ResNet-18 transfer-learning model.

**Status:** the from-scratch CNNs are trained and evaluated.
The ResNet-18 model is not implemented yet.

## Project Objectives

- Classify images across 20 selected Food-101 categories.
- Train custom CNNs from scratch (a baseline and a larger model).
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

The 20 classes are: pizza, hamburger, hot_dog, french_fries,
fried_rice, risotto, paella, spaghetti_bolognese,
spaghetti_carbonara, lasagna, ramen, pho, sushi, sashimi,
pancakes, waffles, cheesecake, chocolate_cake, ice_cream,
cup_cakes.

### Dataset Split

| Split | Images | Per class |
|-------|--------|-----------|
| Training | 12,000 | 600 |
| Validation | 3,000 | 150 |
| Testing | 5,000 | 250 |

The split is stratified and generated with seed 42, so every
model uses the same images. `splits.csv` lists the assignment
of each image.

## Installation

Python 3.11 is recommended.

```bash
git clone https://github.com/Mann-Singh/food101-classifier.git
cd food101-classifier

conda create -n food101 python=3.11 -y
conda activate food101

pip install -r requirements.txt
```

## Dataset Download

`main.py` downloads Food-101 into `data/` through torchvision
on its first run. To use the Kaggle copy instead, run this
first:

```bash
python download.py
```

## Training

These commands train each model with the number of epochs used
for the results below, then evaluate it on the test set:

```bash
python main.py --model cnn --epochs 50
python main.py --model cnn_baseline --epochs 34
```

Other settings (batch size, learning rate, seed, classes) are in
`config.json`. NVIDIA CUDA, Apple Silicon (MPS) and CPU are
supported; the device is chosen automatically.

Training overwrites that model's checkpoint and results. Results
can differ slightly between runs, even with a fixed seed.

## Evaluation

To evaluate a saved checkpoint without retraining:

```bash
python main.py --model cnn --eval-only
python main.py --model cnn_baseline --eval-only
```

Checkpoints are saved in `checkpoints/` and are not included in
the repository, so train the model first on a fresh clone.

Each run writes these to `results/<model>/`:

- `test_metrics.json`: accuracy, macro-F1, per-class scores and
  most common confusions
- `confusion_matrix.png` and `.csv`
- `learning_curves.png` and `history.json`
- `first_predictions.png` and `errors_1.png` to `errors_3.png`
- `predictions.csv`: the prediction for every test image

## Results

| Model | Parameters | Epochs | Best validation accuracy | Test accuracy | Test macro-F1 |
|-------|------------|--------|--------------------------|---------------|---------------|
| Baseline CNN | 424,852 | 34 | 62.03% | 66.16% | 0.6629 |
| CNN | 1,441,716 | 50 | 73.10% | 78.16% | 0.7805 |
| ResNet-18 | - | - | - | - | - |

The two CNNs were trained for different numbers of epochs. At
34 epochs, their best validation accuracies were 62.03%
(baseline) and 70.27% (CNN).

Most common test confusions for the CNN (true → predicted):

- fried_rice → paella (33 of 250)
- chocolate_cake → cheesecake (31)
- pizza → lasagna (27)
- sashimi → sushi (25)

## Project Structure

| File | Purpose |
|------|---------|
| `main.py` | Runs setup, data, model, training and evaluation |
| `src/dataset.py` | Data download, split and transforms |
| `src/cnn.py` | Baseline CNN and CNN |
| `src/resnet.py` | ResNet-18 (not yet implemented) |
| `src/train.py` | Loss, optimizer and training loop |
| `src/evaluate.py` | Test metrics and confusion matrix |
| `src/visualize.py` | Learning curves and example predictions |
| `src/utils.py` | Config, device and seed helpers |

## Individual Contributions

### Manjot Singh
- Dataset preparation and preprocessing
- Baseline CNN and CNN architectures
- Shared training pipeline
- Evaluation pipeline and visualizations
- CNN experiments and analysis

### Nicholas Chang
- ResNet-18 architecture and fine-tuning (in progress)
- ResNet experiments and analysis (in progress)
