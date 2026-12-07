# ChestMNIST (multi-label)

A first multi-label study: each 28x28 chest X-ray can carry several findings at once, so the target is 14 independent binary flags (the NIH ChestX-ray14 taxonomy) rather than one class. The head is 14 sigmoids with binary cross-entropy, scored with per-class AUC. This is the multi-label sibling of [pneumonia_mnist](../pneumonia_mnist/), and a scaffold to build on.

## Labels

Each image has a 14-dimensional 0/1 label vector, one flag per finding. An image can have any number of flags set, including none (the most common case).

| Index | Finding | Index | Finding |
| --- | --- | --- | --- |
| 0 | Atelectasis | 7 | Pneumothorax |
| 1 | Cardiomegaly | 8 | Consolidation |
| 2 | Effusion | 9 | Edema |
| 3 | Infiltration | 10 | Emphysema |
| 4 | Mass | 11 | Fibrosis |
| 5 | Nodule | 12 | Pleural thickening |
| 6 | Pneumonia | 13 | Hernia |

![ChestMNIST samples: no finding, then one column per finding](images/samples.png)

Each column after the first shows images with that single finding and no others. At 28x28 most findings are not visually distinguishable, which is why per-class AUC is the honest metric here.

## Notebook

- [notebook.ipynb](notebook.ipynb): npz loading, a small CNN with 14 sigmoid outputs, a baseline run, and per-class AUC.

## Concepts covered

Multi-label vs. single-label classification, sigmoid + binary cross-entropy over many labels, per-class AUC, and heavy label imbalance (most labels are 0).

## Data

The MedMNIST `chestmnist.npz`, fetched from [Zenodo](https://zenodo.org/records/10519652) (Yang et al., MedMNIST v2) by the self-contained [download_data.py](download_data.py). On Colab, `colab_bootstrap("chest-mnist")` fetches it on first launch.

```bash
uv run python chest-mnist/download_data.py
```
