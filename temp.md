# Food-101 Image Classification

A PyTorch project comparing two convolutional neural networks trained from scratch with an ImageNet-pretrained ResNet-50 fine-tuned for food image classification.

We use a 20-class subset of Food-101 and evaluate each model on the same train, validation, and test split.

## Results

| Model | Parameters | Epochs | Best validation accuracy | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|---:|---:|
| Baseline CNN | 424,852 | 50 | 66.80% (epoch 41) | 71.48% | 0.7143 |
| CNN | 1,441,716 | 50 | 73.10% (epoch 48) | 78.16% | 0.7805 |
| ResNet-50 | 23,549,012 | 15 (3 + 12) | 90.07% (epoch 12) | 93.32% | 0.9331 |

The ResNet-50 uses ImageNet-pretrained weights and is fine-tuned in two stages. Its comparison with the CNNs reflects both pretraining and differences in architecture and training settings.

## Dataset

Food-101 contains 101,000 images across 101 food categories. This project uses the following 20 classes:

`pizza`, `hamburger`, `hot_dog`, `french_fries`, `fried_rice`, `risotto`, `paella`, `spaghetti_bolognese`, `spaghetti_carbonara`, `lasagna`, `ramen`, `pho`, `sushi`, `sashimi`, `pancakes`, `waffles`, `cheesecake`, `chocolate_cake`, `ice_cream`, `cup_cakes`

| Split | Images | Images per class |
|---|---:|---:|
| Training | 12,000 | 600 |
| Validation | 3,000 | 150 |
| Test | 5,000 | 250 |

The 750 official training images per class are split into training and validation sets using stratification and random seed 42. The official test images form the test set. The split manifest is saved as `splits.csv`.

Images are resized or cropped to 224×224 and normalized using ImageNet mean and standard deviation. Training images use random resized crops, horizontal flips, and rotations up to 10 degrees. Validation and test images use resizing and center cropping.

## Models

### Baseline CNN

A four-block sequential CNN with one convolution per block. It uses batch normalization, ReLU, max pooling, global average pooling, and dropout.

### CNN

A deeper sequential CNN with two convolutions per block. It uses batch normalization, ReLU, max pooling, adaptive average pooling, and dropout. The baseline and larger CNN differ in both depth and classifier design.

### ResNet-50

A torchvision ResNet-50 initialized with ImageNet weights. The final 1,000-class layer is replaced with dropout and a 20-class linear layer. Training first freezes the backbone and trains the new classification head for 3 epochs. It then fine-tunes the full model for 12 epochs, using separate learning rates for the head and backbone.

## Setup

Python 3.11 is recommended.

```bash
git clone https://github.com/Mann-Singh/food101-classifier.git
cd food101-classifier

python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

The dataset is downloaded through torchvision on the first run. To use the Kaggle copy instead, run:

```bash
python download.py
```

## Training and evaluation

Train each model and evaluate its best-validation checkpoint on the test set:

```bash
python main.py --model cnn_baseline --epochs 50
python main.py --model cnn --epochs 50
python main.py --model resnet
```

The ResNet schedule is configured in `config.json` and runs for 3 head-training epochs followed by 12 fine-tuning epochs.

To evaluate a previously saved checkpoint without retraining:

```bash
python main.py --model cnn_baseline --eval-only
python main.py --model cnn --eval-only
python main.py --model resnet --eval-only
```

Model settings, class names, batch size, and random seed are in `config.json`. The code selects CUDA, Apple Silicon MPS, or CPU automatically. GPU operations may produce small differences between runs.

## Outputs

Each run saves its checkpoint under `checkpoints/` and results under `results/<model>/`, including:

- `history.json` and `learning_curves.png`
- `test_metrics.json` with accuracy, macro-F1, per-class metrics, and common confusions
- `confusion_matrix.csv` and `confusion_matrix.png`
- `predictions.csv`
- `first_predictions.png` and `errors_1.png` through `errors_3.png`

Checkpoints are not included in the repository. Train a model before using its `--eval-only` command.

## Repository structure

| Path | Description |
|---|---|
| `main.py` | Training, evaluation, and visualization entry point |
| `config.json` | Dataset, model, and training settings |
| `download.py` | Optional Kaggle dataset setup |
| `splits.csv` | Saved dataset split manifest |
| `src/dataset.py` | Dataset loading, split, and image transforms |
| `src/cnn.py` | Baseline and larger CNN architectures |
| `src/resnet.py` | ResNet construction and fine-tuning |
| `src/train.py` | CNN training loop |
| `src/evaluate.py` | Test metrics and confusion matrices |
| `src/visualize.py` | Learning curves and prediction/error figures |
| `results/` | Model histories, metrics, and generated figures |

## Individual contributions

**Manjot Singh:** dataset pipeline and split; baseline and larger CNN architectures; shared training loop; CNN training, evaluation, plots, and analysis.

**Nicholas Chang:** ResNet-50 implementation and fine-tuning; ResNet training and evaluation settings; ResNet results and figures.

## References

- Bossard, L., Guillaumin, M., and Van Gool, L. “Food-101 – Mining Discriminative Components with Random Forests.” *European Conference on Computer Vision*, 2014.
- He, K., Zhang, X., Ren, S., and Sun, J. “Deep Residual Learning for Image Recognition.” *IEEE Conference on Computer Vision and Pattern Recognition*, 2016.
