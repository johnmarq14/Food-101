# Food-101: From-Scratch CNN vs. Transfer Learning

CECS 456 final project (Option 4). This project classifies 20 Food-101 categories and compares two models:

| | Model | Description |
|---|---|---|
| A | **Scratch CNN** | A VGG-style CNN (5 conv stages, BatchNorm, global average pooling, about 4.7M parameters) trained from random initialization |
| B | **ResNet-50 (transfer)** | An ImageNet-pretrained ResNet-50 with a new 20-way head. It trains the head only for 2 epochs, then fine-tunes the whole network |

Both models use the **same split, the same preprocessing and augmentation, and the same metrics**.

## Classes (20)

The classes are chosen so that most of them come in groups of look-alike dishes. This lets the error analysis show which visually similar foods get confused. The full list is in `src/food101/classes.py`:

| Look-alike group | Classes |
|---|---|
| Red meat | steak, filet_mignon, prime_rib, pork_chop |
| Noodle soup | ramen, pho |
| Chocolate dessert | chocolate_cake, chocolate_mousse, tiramisu |
| Spaghetti | spaghetti_bolognese, spaghetti_carbonara |
| Sandwich | hamburger, pulled_pork_sandwich |
| Tortilla | tacos, nachos |
| Raw fish | sushi, sashimi |
| Distinctive (control) | pizza, french_fries, caesar_salad |

## Data split

- **Test:** the official Food-101 test images for these classes (250 per class, 5,000 total). They are never used for training or model selection.
- **Train / validation:** the official 750 training images per class, split per class 85% / 15% with seed 42. That gives about 638 train and 112 validation images per class.
- Exact duplicate images found in more than one split (by MD5 hash) are removed from the later split, so nothing leaks into validation or test.
- `scripts/prepare_data.py` writes the split to `data/food20/split.json`, and every model reads that same file. Per-class counts are in `data/food20/class_counts.csv`.

## Setup

Python 3.10 or newer.

```bash
git clone https://github.com/johnmarq14/Food-101.git
cd Food-101
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The code picks the fastest device automatically: an NVIDIA GPU (CUDA), then an Apple Silicon GPU (MPS), then the CPU. On an M-series Mac, also run `export PYTORCH_ENABLE_MPS_FALLBACK=1`.

## 1. Get the data

**Option A (automatic):** download the official archive, about 5 GB, from ETH Zurich:

```bash
python scripts/prepare_data.py --raw-root data/raw --download
```

**Option B (Kaggle):** download the [Food-101 dataset from Kaggle](https://www.kaggle.com/datasets/dansbecker/food-101), unzip it, and point the script at the folder. The script finds the `images/` and `meta/` folders inside it:

```bash
python scripts/prepare_data.py --raw-root ~/Downloads/food-101
```

Either way, the script writes the 20-class subset, resized so the shorter side is 256 px, to `data/food20/`. It also writes `split.json` there.

## 2. Train

```bash
python scripts/train.py --config configs/scratch_cnn.yaml   # Model A, 40 epochs
python scripts/train.py --config configs/resnet50.yaml      # Model B, 12 epochs
```

All hyperparameters are in `configs/*.yaml`. Each run writes `runs/<name>/history.json` (per-epoch train and validation loss, accuracy and macro-F1) and `best.pt` (the weights with the best validation macro-F1). If training gets interrupted, add `--resume` to continue from the last finished epoch.

## 3. Evaluate on the test set

```bash
python scripts/evaluate.py --run runs/scratch_cnn
python scripts/evaluate.py --run runs/resnet50
```

This writes `runs/<name>/eval/`, which contains: accuracy, macro-F1 and top-5 accuracy (`metrics.json`), a per-class report, a confusion matrix (PNG and CSV), the most frequent confusions, every prediction, and image grids of the most confident mistakes and of correct predictions.

## 4. Compare the models

```bash
python scripts/compare.py --runs runs/scratch_cnn runs/resnet50
```

This writes `results/`, which contains:
- a comparison table, a look-alike group analysis and the top confusions (`comparison.md`)
- learning curves side by side (`learning_curves.png`)
- per-class F1 for both models (`per_class_f1.png`)

## Google Colab

`notebooks/colab.ipynb` runs the same steps on a free Colab GPU. Choose Runtime → Change runtime type → GPU first.

## Quick check

`bash tests/smoke_test.sh` runs the whole pipeline in about 2 minutes on a tiny fake dataset. It only checks that the code runs; the numbers it prints mean nothing.

## Reproducibility

The seed is fixed (42) for the split, the weight initialization and data shuffling. GPU kernels, especially on MPS, are not bit-for-bit deterministic, so repeated runs can differ slightly, typically by a fraction of a percent.

## Repository layout

```
configs/            hyperparameters for each model
scripts/            prepare_data.py, train.py, evaluate.py, compare.py
src/food101/        classes, dataset/transforms, models, training loop, plots
notebooks/          Colab notebook
tests/              smoke test on fake data
```

## References

- L. Bossard, M. Guillaumin, L. Van Gool. *Food-101 – Mining Discriminative Components with Random Forests.* ECCV 2014. Dataset: https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/
- K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016.
- K. Simonyan, A. Zisserman. *Very Deep Convolutional Networks for Large-Scale Image Recognition.* ICLR 2015. This is the design basis for the scratch CNN.
- Pretrained ResNet-50 weights (`IMAGENET1K_V2`) come from [torchvision](https://pytorch.org/vision/stable/models.html). Built with PyTorch, torchvision, scikit-learn and matplotlib.
