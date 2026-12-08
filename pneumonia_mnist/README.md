# PneumoniaMNIST

The same normal vs. pneumonia task on the MedMNIST PneumoniaMNIST subset: center-cropped, intensity-normalized 28x28 grayscale images with a real validation split of about 520 images. It "just works" where the full-resolution study struggled, which is itself instructive (see the chest study's [WRITEUP.md](../chest-x-ray-images-pneumonia/WRITEUP.md)).

## Labels

| Label | Class |
| --- | --- |
| 0 | Normal |
| 1 | Pneumonia |

![Normal vs. pneumonia samples at 28x28](images/samples.png)

At 28x28 most of the fine texture is gone, and what is left is mainly overall lung brightness and haziness. Compare with the [full-resolution samples](../chest-x-ray-images-pneumonia/README.md#labels).

## Notebooks

| Notebook | Approach |
| --- | --- |
| [01_adam](01_adam.ipynb) | Small dense and CNN nets trained with Adam |
| [02_adamw](02_adamw.ipynb) | The same, with AdamW (decoupled weight decay) |
| [03_small_cnn](03_small_cnn.ipynb) | A from-scratch CNN with val-AUC selection, threshold tuning, and Grad-CAM (mirrors chest [06](../chest-x-ray-images-pneumonia/06_densenet121_transferring.ipynb)) |
| [04_ensemble](04_ensemble.ipynb) | A two-CNN ensemble with test-time augmentation, calibration, balanced and clinical operating points, and Grad-CAM (mirrors chest [07](../chest-x-ray-images-pneumonia/07_ensemble.ipynb)) |

## Results

Test set of 624 images (62.5% pneumonia), from the Colab runs of 2026-12-08. Each threshold is chosen on validation and only applied to test: max F1 for 03, and sensitivity >= 0.95 on validation for 04. Result files are in [results/](results/pneumonia_mnist/).

| Model | Test AUC (95% CI) | Acc @0.5 | Acc (tuned) | Recall (tuned) | Specificity (tuned) | Missed pneumonia (tuned) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [03 small CNN](03_small_cnn.ipynb) | 0.958 (0.942 to 0.973) | 0.902 | 0.873 | 0.979 | 0.697 | 8 of 390 |
| [04 two-CNN ensemble, TTA, temperature-scaled](04_ensemble.ipynb) | 0.965 (0.951 to 0.978) | 0.902 | 0.901 | 0.956 | 0.808 | 17 of 390 |

At 28x28 the ensemble nearly matches the full-resolution chest ensemble (0.970), so curated, registered inputs recover most of what downsampling costs the raw chest films (see the chest [writeup](../chest-x-ray-images-pneumonia/WRITEUP.md)).

## Concepts covered

Working on a curated benchmark, comparing optimizers (Adam vs. AdamW), class weighting, and seeing how much of the "hard" real-world performance is about data curation rather than the model. Notebooks 03 and 04 add the chest study's toolkit at 28x28: model ensembling, test-time augmentation, probability calibration, threshold selection, and Grad-CAM.

## Data

The MedMNIST `pneumoniamnist.npz` (about 4 MB), fetched from [Zenodo](https://zenodo.org/records/10519652) (Yang et al., MedMNIST v2). No Kaggle account or machine-local `tfds` build is required. The URL and SHA-256 live in the self-contained [download_data.py](download_data.py).

```bash
uv run python pneumonia_mnist/download_data.py
```

On Colab, `colab_bootstrap("pneumonia_mnist")` fetches it on first launch. See the [top-level README](../README.md#running-on-google-colab) for the Colab flow.
