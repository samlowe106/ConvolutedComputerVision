# Convoluted Computer Vision

A handful of personal deep-learning and computer-vision studies, spanning CNNs, transfer learning, transformers, model calibration, segmentation, multi-label, and distribution shift. Each subdirectory is a self-contained study with its own README, notebooks, and data-fetching script.

## Studies

| Study | Task | Highlights |
| --- | --- | --- |
| [chest-x-ray-images-pneumonia](chest-x-ray-images-pneumonia/) | Pneumonia vs. normal (full-res X-ray) | Transfer learning, a CNN+transformer hybrid, and a calibrated backbone ensemble with Grad-CAM. Fixes a broken eval setup ([writeup](chest-x-ray-images-pneumonia/WRITEUP.md)). |
| [pneumonia_mnist](pneumonia_mnist/) | Pneumonia vs. normal (MedMNIST 28x28) | The same task on a curated benchmark; optimizers, a small-CNN ensemble, calibration, and Grad-CAM. |
| [mnist](mnist/) | Handwritten digits | CNN fundamentals warm-up. |
| [cifar-10](cifar-10/) | 10-class natural images | CNNs on color images plus augmentation. |

## Results

Pneumonia detection on the full-resolution chest X-rays (official test set of 624 images, 62.5% pneumonia). All four models were trained on the same hash-based patient split. Each picks its decision threshold on validation and only applies it to test: "tuned" is the max-F1 threshold for 04 to 06 and the "sensitivity >= 0.95 on val" operating point for 07.

| Model | Test AUC (95% CI) | Acc @0.5 | Recall @0.5 | Acc (tuned) | Recall (tuned) | Specificity (tuned) | Missed pneumonia (tuned) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [CNN from scratch, 150x150](chest-x-ray-images-pneumonia/04_gap.ipynb) | 0.917 (0.894 to 0.938) | 0.688 | 0.510 | 0.809 | 0.962 | 0.556 | 15 of 390 |
| [CNN + transformer, 150x150, Platt-calibrated](chest-x-ray-images-pneumonia/05_attention.ipynb) | 0.944 (0.926 to 0.960) | 0.796 | 0.982 | 0.787 | 0.992 | 0.444 | 3 of 390 |
| [DenseNet-121, fine-tuned](chest-x-ray-images-pneumonia/06_densenet121_transferring.ipynb) | 0.957 (0.938 to 0.972) | 0.904 | 0.979 | 0.830 | 0.990 | 0.564 | 4 of 390 |
| [DenseNet-121 + EfficientNetV2-B0 ensemble, TTA, calibrated](chest-x-ray-images-pneumonia/07_ensemble.ipynb) | **0.970** (0.956 to 0.982) | 0.840 | 0.992 | **0.913** | 0.959 | **0.838** | 16 of 390 |

Pretrained backbones win on about 4.4k training images, and the ensemble ranks best. Its sensitivity-targeted threshold trades 12 more missed cases for 64 fewer false alarms than 06; at its calibrated 0.5 point it misses 3. Validation AUC is about 0.99 for 05 to 07 against 0.95 for 04, so the test set (a different class balance and draw) costs every model a few points. See the chest study's [writeup](chest-x-ray-images-pneumonia/WRITEUP.md) for how a broken evaluation setup hid all of this at first.

### Scaffolds (new, to build out on Colab)

| Study | Task | Highlights |
| --- | --- | --- |
| [oxford-pet-segmentation](oxford-pet-segmentation/) | Semantic segmentation (pixel labels) | A small U-Net on the Oxford-IIIT Pet trimaps. Dense prediction, IoU/Dice. |
| [chest-mnist](chest-mnist/) | Multi-label chest findings (28x28) | 14 independent binary labels, per-class AUC. |
| [camelyon17-wilds](camelyon17-wilds/) | Tumor detection under domain shift | Train and test across different hospitals; out-of-distribution generalization. |

## Running on Google Colab

The training notebooks run on Colab (free GPU) unchanged. The first cell calls `colab_bootstrap("<study>")`, which mounts Google Drive, checks that a GPU is attached, and fetches the dataset on first launch. The code stays on GitHub, while the (gitignored) data and `*.keras` checkpoints live on Drive under `MyDrive/cv-checkpoints/`, so they survive session disconnects. Locally the same notebooks fall back to each study's `data/` directory, with no Drive or Colab required.

[![chest 07 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samlowe106/ConvolutedComputerVision/blob/main/chest-x-ray-images-pneumonia/07_ensemble.ipynb)
[![pneumonia-mnist in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samlowe106/ConvolutedComputerVision/blob/main/pneumonia_mnist/01_adam.ipynb)

### Data fetching

Each study has its own self-contained `download_data.py` next to its notebooks. The script declares its download URL and SHA-256 and defines a `fetch(data_dir)` function, composing the shared [pooch](https://www.fatiando.org/pooch/) helpers in [src/visualization/datasets.py](src/visualization/datasets.py). `colab_bootstrap(study=...)` imports that script and runs `fetch()` on first launch, and you can also run it directly:

```bash
uv run python mnist/download_data.py
```

See each study's README for its specific data source.

## Installation

You need a Python version compatible with [pyproject.toml](pyproject.toml) and [uv](https://docs.astral.sh/uv/). Run `uv sync` to install the dependencies, which also installs the shared `visualization` package in editable mode so the notebooks can `import visualization`.

## Tests

The shared helpers (results recording, calibration, the patient-grouped split) have unit tests that need only the scientific stack, not TensorFlow:

```bash
uv run --no-project --with pytest --with numpy --with scipy --with scikit-learn --with pandas pytest tests
```

CI runs these and the pre-commit hooks on every push and pull request ([.github/workflows/ci.yml](.github/workflows/ci.yml)).

## License

Please consult the [license file](LICENSE).
