"""Test-set results that persist across notebooks.

Each binary-classification notebook calls :func:`record_results` once at the end with its
test labels, test probabilities, and the decision threshold it chose on validation. That
writes ``<results_dir>/<name>.json``, and :func:`load_results` gathers every saved run into
one table, so the comparison in ``07_ensemble`` and the README results table come from the
same numbers instead of being copied by hand.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def binary_metrics(y_true, proba, threshold):
    """Confusion-matrix metrics for ``proba >= threshold`` against 0/1 labels."""
    y_true = np.asarray(y_true).ravel().astype(int)
    pred = (np.asarray(proba).ravel() >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    return {
        "threshold": float(threshold),
        "accuracy": (tp + tn) / len(y_true),
        "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def bootstrap_auc_ci(y_true, proba, n_boot=1000, alpha=0.05, seed=0):
    """Percentile bootstrap ``(low, high)`` interval for ROC-AUC, resampling test images.

    Resamples that happen to contain one class only are skipped, since AUC is undefined
    there.
    """
    y_true = np.asarray(y_true).ravel()
    proba = np.asarray(proba).ravel()
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if np.unique(y_true[idx]).size < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], proba[idx]))
    low, high = np.quantile(aucs, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def record_results(
    name,
    y_true,
    proba,
    threshold,
    results_dir,
    approach="",
    threshold_rule="",
    **extra,
):
    """Compute test metrics and save them to ``<results_dir>/<name>.json``.

    ``threshold`` is the operating point chosen on the validation set, and
    ``threshold_rule`` says how (for example "max F1 on val"); metrics are also reported at
    the default 0.5 for comparison. Extra keyword arguments (for example a fitted
    temperature) are stored alongside. Returns the saved dict.
    """
    low, high = bootstrap_auc_ci(y_true, proba)
    result = {
        "name": name,
        "approach": approach,
        "threshold_rule": threshold_rule,
        "n_test": int(len(np.asarray(y_true).ravel())),
        "auc": float(roc_auc_score(y_true, proba)),
        "auc_ci95": [low, high],
        "at_0.5": binary_metrics(y_true, proba, 0.5),
        "at_threshold": binary_metrics(y_true, proba, threshold),
        **extra,
    }
    path = Path(results_dir) / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(
        f"[record_results] {name}: AUC {result['auc']:.4f} "
        f"(95% CI {low:.4f} to {high:.4f}) -> {path}"
    )
    return result


def load_results(results_dir):
    """Load every saved result in ``results_dir`` as a DataFrame, one row per run."""
    import pandas as pd

    rows = []
    for path in sorted(Path(results_dir).glob("*.json")):
        r = json.loads(path.read_text())
        t, d = r["at_threshold"], r["at_0.5"]
        rows.append(
            {
                "name": r["name"],
                "approach": r.get("approach", ""),
                "AUC": round(r["auc"], 4),
                "AUC 95% CI": "{:.3f} to {:.3f}".format(*r["auc_ci95"]),
                "acc @0.5": round(d["accuracy"], 3),
                "rule": r.get("threshold_rule", ""),
                "threshold": round(t["threshold"], 3),
                "acc": round(t["accuracy"], 3),
                "sensitivity": round(t["sensitivity"], 3),
                "specificity": round(t["specificity"], 3),
                "false neg": t["fn"],
            }
        )
    return pd.DataFrame(rows)
