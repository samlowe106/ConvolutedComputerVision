import json

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score


def test_binary_metrics_counts(results):
    y = np.array([1, 1, 1, 0, 0])
    p = np.array([0.9, 0.6, 0.2, 0.7, 0.1])
    m = results.binary_metrics(y, p, 0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 1)
    assert m["sensitivity"] == pytest.approx(2 / 3)
    assert m["specificity"] == pytest.approx(1 / 2)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["accuracy"] == pytest.approx(3 / 5)


def test_threshold_is_inclusive(results):
    m = results.binary_metrics([1], [0.5], 0.5)
    assert m["tp"] == 1


def test_bootstrap_ci_brackets_auc(results):
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    p = np.clip(0.3 * y + rng.normal(0.35, 0.2, 400), 0, 1)
    low, high = results.bootstrap_auc_ci(y, p, n_boot=300)
    assert low < roc_auc_score(y, p) < high
    assert 0 < high - low < 0.2


def test_record_and_load_round_trip(results, tmp_path):
    y = np.array([0, 0, 1, 1, 1, 0, 1, 0])
    p = np.array([0.1, 0.4, 0.8, 0.6, 0.3, 0.2, 0.9, 0.7])
    saved = results.record_results(
        "demo", y, p, 0.5, tmp_path, approach="toy", threshold_rule="fixed", extra=1
    )
    on_disk = json.loads((tmp_path / "demo.json").read_text())
    assert on_disk == saved
    assert on_disk["extra"] == 1
    assert on_disk["auc"] == pytest.approx(roc_auc_score(y, p))

    table = results.load_results(tmp_path)
    assert list(table["name"]) == ["demo"]
    assert table.loc[0, "rule"] == "fixed"
    assert table.loc[0, "false neg"] == saved["at_threshold"]["fn"]
