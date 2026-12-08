# Why the chest X-ray models underperformed (and how it was fixed)

_Investigation notes, started 2026-06-25, last updated 2026-12-07._

## TL;DR

The full-resolution chest X-ray models were never fundamentally worse learners than the `pneumonia_mnist` models. The **evaluation and model selection were broken**, which made every model look bad and made tuning impossible. Two problems dominated:

1. The shipped **validation set was 16 images** (8 NORMAL, 8 PNEUMONIA), so `val_loss` was pure noise and the "best model" checkpoint was effectively random.
2. One copy of the class-weight helper was **inverted**, up-weighting the majority class and pushing models to predict "pneumonia" for everything.

`pneumonia_mnist` "just worked" mostly because MedMNIST ships a real validation split of about 520 images and pre-curated images, not because the task is easier. With the evaluation fixed, the same architectures reach 0.99 validation AUC, and a pretrained ensemble reaches 0.970 test AUC.

## Symptom

The convnets reached 0.90+ **train** accuracy but looked terrible on validation. In every chest X-ray notebook the val metrics were pinned at noise:

```
val_accuracy: 0.5000 ... val_recall: 1.0000 - val_tn: 0.0000 - val_tp: 8.0000
```

`val_tn=0, val_tp=8` means the model predicted PNEUMONIA for all 16 val images, so accuracy sat at exactly 0.5. When it moved, it jumped between 0.375, 0.5625, and 0.8125, because **each image is 6.25% of the score**.

## Root causes (ranked)

### 1. The 16-image validation set

`ModelCheckpoint(monitor='val_loss', save_best_only=True)` selected whichever epoch got the luckiest draw on 16 images. There was no usable early-stopping signal and no way to compare architectures. The 95% confidence interval on a validation accuracy estimate, ±1.96·√(p(1-p)/n) at p ≈ 0.9, shows why no amount of "slightly bigger" helps:

| val size | 95% CI on val accuracy |
| --- | --- |
| 16 (original) | ±15% |
| 48 (3x) | ±8.5% |
| about 790 (15% of train) | ±2.1% |

Model selection compares candidates that differ by 1 to 3%. The noise band has to sit below that, which means hundreds of images, not dozens.

### 2. Inverted class weights

Two versions of the helper disagreed:

- `total / (2 * count)` (inverse frequency) gave `normal: 1.000, pneumonia: 0.346`, which is correct.
- `sum / len` (frequency) gave `normal: 0.347, pneumonia: 1.000`, which is backwards.

The second form weights each class _proportionally_ to its frequency, so it up-weights the majority (pneumonia) and reinforces the all-pneumonia collapse seen in the old transfer notebook (`recall: 1.0, tn: 0` for all 25 epochs). Every notebook now uses the shared inverse-frequency `class_weights` helper in [src/visualization/weights.py](../src/visualization/weights.py).

### 3. Patient leakage risk

Images are multi-per-patient: 3,875 pneumonia images span 1,635 `personN` ids (about 2.4 each), and NORMAL `IM-####` studies have up to 6 images. A naive image-level split puts the same patient in train _and_ val, which gives an optimistic val score that doesn't transfer. Splits must be **grouped by patient**.

### 4. Misleading metric

The test set is 62.5% pneumonia, so an all-pneumonia predictor scores 62.5% "accuracy". Report **ROC-AUC and the confusion matrix**, not accuracy.

### 5. Shuffled evaluation corrupted the confusion matrices

`image_dataset_from_directory` defaults to **`shuffle=True`**, and the underlying `tf.data` shuffle **reshuffles on every iteration**. The chest notebooks then read the test set twice, in separate passes:

```python
y_true = np.concatenate([y for x, y in test_ds])  # pass 1: one order
y_pred = np.round(model.predict(test_ds))          # pass 2: a DIFFERENT order
confusion_matrix(y_true, y_pred)                    # labels vs predictions of different images
```

So every confusion matrix paired each image's label with _some other image's_ prediction. It measured the model against noise, which inflates the off-diagonal (false positives and false negatives) toward what random guessing produces. The "lots of false negatives" first noticed in `04_gap` was largely this artifact.

What makes it sneaky: the per-epoch `val_recall` and `val_precision` printed by `fit` are **correct**, because Keras computes them per batch, where labels and predictions never separate. Only the separately reconstructed confusion matrix was corrupted, so the headline metrics looked plausible while the confusion matrix lied. A quick check is to iterate the test set twice and compare the label orders; with the default shuffle they differ.

**Fix:** evaluation sets must be deterministic. The `validation` and `test` loaders in all chest notebooks use `shuffle=False` (train stays shuffled), so two passes agree and `y_true` lines up with `predict`.

**Scope:** only the chest notebooks were affected, since they build datasets with `image_dataset_from_directory`. The `pneumonia_mnist`, `mnist`, and `cifar-10` notebooks load in-memory arrays and were already aligned.

### 6. The split differed between machines

The split script originally used scikit-learn's `GroupShuffleSplit`. The Colab copy of the data and the local copy ended up with different splits (train/val of 4,461/771 on Colab against 4,442/790 locally) from the same pool of 5,232 images, so results from the two were not on the same validation set. [split_data.py](split_data.py) now assigns patients by hashing `(seed, class, patient id)`, which gives the same split on every machine and library version. It records the split in `split.json`, and [download_data.py](download_data.py) re-splits any data directory whose marker is missing or out of date, so the Drive copy updates itself on the next notebook run. Re-splitting also deletes the cached `class_weights.json`, which depends on the training split.

### Smaller issues

- `Flatten` into `Dense(1024)` is about 40M parameters in one layer (about 850 s/epoch at 150x150); a `GlobalAveragePooling2D` head is smaller, regularizes better, and trains faster.
- `RandomFlip("horizontal")` is anatomically wrong for chest X-rays (the heart is left of midline), so it was dropped.
- One notebook wrote `best_model.keras` but loaded a stale `best_model_resizing_dense.keras`.
- A single `ModelCheckpoint` was reused across `model_1` to `model_5` in one notebook.
- There was no `EarlyStopping` or `ReduceLROnPlateau` (both need a real val set first).

## Why `pneumonia_mnist` fits more easily

Same images conceptually, very different conditions:

1. **A real val split** (about 520 images), so `val_loss` is a real signal and checkpointing works. This is the dominant factor.
2. **Curated inputs**: MedMNIST images are center-cropped, registered, intensity-normalized, and downsampled to 28x28, which removes exactly the nuisance variance (size, contrast, rotation, borders, burned-in annotations) that the full-resolution net otherwise has to fight.
3. **Small inputs** fit the tiny dense nets without much room to overfit.
4. The class-weight bug hurt the MNIST notebooks too, but didn't sink them because pneumonia is also the test-set majority there.

## What was changed

- **Regroup**: [split_data.py](split_data.py) re-pools `train` and `val` and carves a **stratified, patient-grouped** validation set (about 15%), leaving the official `test` set untouched for comparability. Patients are assigned by hash, so the split is the same everywhere (root cause 6).
- **Callbacks**: a `make_callbacks(filepath)` helper (ModelCheckpoint, `EarlyStopping`, `ReduceLROnPlateau`) in every training notebook. Each model checkpoints to its own file, and selection and early stopping monitor `val_auc`, which is threshold-free and robust to the 74/26 class imbalance.
- **Class weights**: proper inverse-frequency weighting everywhere through the shared, cached `class_weights` helper. Now `normal: 1.000, pneumonia: 0.348` (minority up-weighted).
- **GAP head**: swapped `Flatten` for `GlobalAveragePooling2D` in the CNN models, collapsing the 42M-parameter dense head to about 0.5M. The pure-MLP baselines and [03_mnist_transferring_and_resizing](03_mnist_transferring_and_resizing.ipynb) were left alone (the latter transfers dense-layer weights, so the head shape must stay fixed).
- **Deterministic evaluation**: `shuffle=False` on the validation and test loaders in every chest notebook (root cause 5).
- **Threshold selection**: each notebook picks its decision threshold on validation (max F1, or a clinical sensitivity target in 07) and only applies it to test.
- **Calibration**: [05_attention](05_attention.ipynb) uses Platt scaling, since class weighting shifts every score toward NORMAL and temperature scaling cannot move the 0.5 point; [07_ensemble](07_ensemble.ipynb) uses temperature scaling.
- **Grad-CAM**: [06](06_densenet121_transferring.ipynb) and [07](07_ensemble.ipynb) show where the DenseNet looks, and [05](05_attention.ipynb) does the same for the CNN+transformer, taken at the last conv layer before the tokens enter the transformer.
- **Recorded results**: notebooks 04 to 07 save their test metrics, with a bootstrap 95% CI on AUC, through `record_results`, and 07 builds its comparison table from those files instead of hand-copied numbers.

Split after the change to hash-based assignment (`seed=42`, `val-frac=0.15`), identical on Colab and locally:

| split | NORMAL | PNEUMONIA | total | % pneumonia |
| --- | ---: | ---: | ---: | ---: |
| train | 1,147 | 3,301 | 4,448 | 74.2% |
| val | 202 | 582 | 784 | 74.2% |
| test | 234 | 390 | 624 | 62.5% |

Reproduce (idempotent, since it always re-pools train and val first):

```bash
uv run python chest-x-ray-images-pneumonia/split_data.py            # apply
uv run python chest-x-ray-images-pneumonia/split_data.py --dry-run  # preview only
```

The other datasets (`pneumonia_mnist`, `mnist`, `cifar-10`) ship with proper splits and need no regrouping.

## Architectures explored

The notebooks walk a progression of approaches to the same binary task, each building on the last:

| Notebook | Input | Approach | Idea |
| --- | --- | --- | --- |
| [01_start](01_start.ipynb) | 150x150 | CNN from scratch (Xception-like), `Flatten` into `Dense` head | full-resolution baseline |
| [02_resizing](02_resizing.ipynb) | 28x28 | CNN from scratch on downsampled images | shrink to the MedMNIST size |
| [02_vgg19_transferring](02_vgg19_transferring.ipynb) | 150x150 | transfer ImageNet VGG19 conv weights | borrow natural-image features |
| [03_mnist_transferring_and_resizing](03_mnist_transferring_and_resizing.ipynb) | 28x28 | transfer conv weights from our PneumoniaMNIST net (13 iterations) | combine resizing and transfer |
| [04_gap](04_gap.ipynb) | 150x150 | CNN from scratch with a `GlobalAveragePooling2D` head, no transfer | kill the dense-head parameter explosion |
| [05_attention](05_attention.ipynb) | 150x150 | hybrid CNN backbone feeding a transformer encoder over the feature-map tokens | add self-attention without a data-hungry pure ViT |
| [06_densenet121_transferring](06_densenet121_transferring.ipynb) | 224x224 | DenseNet-121 (ImageNet), frozen then fine-tuned | a strong pretrained backbone (CheXNet-style) |
| [07_ensemble](07_ensemble.ipynb) | 224x224 | DenseNet-121 and EfficientNetV2-B0 ensemble with TTA, calibration, and Grad-CAM | what a deployable screening aid needs |

## Results

Test-set numbers from the Colab runs of 2026-12-08, all on the hash-based split above. "Tuned" is the threshold chosen on validation: max F1 for 04 to 06 (on Platt-calibrated scores for 05), and the smallest threshold reaching sensitivity >= 0.95 on validation for 07.

| Notebook | Val AUC | Test AUC (95% CI) | Acc @0.5 | Recall @0.5 | FN @0.5 | Tuned threshold | Acc (tuned) | Recall (tuned) | Specificity (tuned) | FN (tuned) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 04_gap | 0.947 | 0.917 (0.894 to 0.938) | 0.688 | 0.510 | 191 | 0.032 | 0.809 | 0.962 | 0.556 | 15 |
| 05_attention | 0.994 | 0.944 (0.926 to 0.960) | 0.796 | 0.982 | 7 | 0.370 | 0.787 | 0.992 | 0.444 | 3 |
| 06_densenet121 | 0.992 | 0.957 (0.938 to 0.972) | 0.904 | 0.979 | 8 | 0.092 | 0.830 | 0.990 | 0.564 | 4 |
| 07_ensemble | 0.997 / 0.995 (members) | 0.970 (0.956 to 0.982) | 0.840 | 0.992 | 3 | 0.876 | 0.913 | 0.959 | 0.838 | 16 |

The 07 members alone reach 0.969 (DenseNet-121) and 0.966 (EfficientNetV2-B0) test AUC. Temperature scaling fit T = 0.78. The 05 Platt fit is a = 1.03, b = 2.57: the slope is about 1, so the class weighting mostly shifted scores rather than over- or under-confident ones, which is the case temperature scaling cannot fix.

Two takeaways from the arc:

- **Resolution is the quiet ceiling.** The 28x28 lineage (02_resizing, 03) exists only to reuse the PneumoniaMNIST transfer, but pneumonia signs barely survive that downsampling.
- **On about 4.4k images, borrowed features beat learned-from-scratch ones.** At the same 150x150 resolution, the from-scratch CNN (04, 0.917) and CNN+transformer (05, 0.944) trail the pretrained DenseNet (06, 0.957), and the two-backbone ensemble (07, 0.970) is best. A from-scratch net is fighting the data budget; transferring from a large source (ImageNet, or ideally a chest-X-ray-pretrained net) is the highest-leverage move.

A gap remains between validation AUC and test AUC for every model: 0.99 against 0.94 to 0.97 for 05 to 07, and 0.95 against 0.92 for 04. The official test set is a different draw with a different class balance (62.5% pneumonia against 74%), which is also why every tuned threshold sits far from 0.5 and why 07 calibrates before choosing one.

## Remaining next steps

1. Test on an external chest X-ray dataset to measure how much of the test score survives a different hospital and scanner.

## Why `GlobalAveragePooling2D` beats `Flatten` into `Dense`

The old head, `Flatten` into `Dense(1024)` on a 150x150 feature stack, is about 40M parameters in a single layer: the overwhelming majority of the model and its main overfitting surface. `GlobalAveragePooling2D` collapses each feature map to its spatial mean, producing one number per channel (for example 512 values) with **zero parameters**, so the classifier head shrinks from tens of millions of weights to a few hundred.

- **Regularization**: there is no giant dense layer to memorize the training set; GAP acts as a structural regularizer (the original motivation in _Network in Network_).
- **Spatial robustness**: averaging over positions makes the head invariant to where a feature appears, instead of tying each pixel location to its own weight.
- **Feature maps as concept maps**: GAP encourages each channel to act as a confidence map for a concept, which is also what makes class activation maps (CAM, and later Grad-CAM) work for localization.

Primary reference: Lin, Chen & Yan, **"Network In Network"** (2013), [arXiv:1312.4400](https://arxiv.org/abs/1312.4400), section 3.2, which introduces global average pooling as a parameter-free replacement for fully connected layers. Follow-up: Zhou et al., **"Learning Deep Features for Discriminative Localization"** (CVPR 2016), [arXiv:1512.04150](https://arxiv.org/abs/1512.04150), which builds CAM on top of a GAP layer.
