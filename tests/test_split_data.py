import json
import random

import pytest


def _make_pool(root, n_pneu_patients=60, n_normal_studies=30, seed=0):
    """Fake Kermany layout: several images per patient, spread over train and val."""
    rnd = random.Random(seed)
    for split in ("train", "val"):
        for cls in ("NORMAL", "PNEUMONIA"):
            (root / split / cls).mkdir(parents=True)
    for p in range(n_pneu_patients):
        for k in range(rnd.randint(1, 4)):
            split = "val" if rnd.random() < 0.05 else "train"
            name = f"person{p}_bacteria_{k}.jpeg"
            (root / split / "PNEUMONIA" / name).touch()
    for s in range(n_normal_studies):
        for k in range(rnd.randint(1, 6)):
            split = "val" if rnd.random() < 0.05 else "train"
            name = f"IM-{s:04d}-{k:04d}.jpeg"
            (root / split / "NORMAL" / name).touch()


def _assignment(plan):
    return {src.name: split for src, (split, _) in plan.items()}


def test_patient_id(split_data):
    assert split_data.patient_id("PNEUMONIA", "person12_virus_3.jpeg") == "person12"
    assert split_data.patient_id("NORMAL", "IM-0115-0001.jpeg") == "IM-0115"
    assert split_data.patient_id("NORMAL", "NORMAL2-IM-1345-0001.jpeg") == (
        "NORMAL2-IM-1345"
    )


def test_split_is_grouped_and_close_to_fraction(split_data, tmp_path):
    _make_pool(tmp_path)
    pool = split_data.gather_pool(tmp_path)
    plan = split_data.plan_split(pool, val_frac=0.15, seed=42)
    total = sum(len(v) for v in pool.values())
    split_data.verify(plan, total)  # raises on leakage or lost files

    for cls in split_data.CLASSES:
        n = len(pool[cls])
        n_val = sum(1 for _, (s, c) in plan.items() if c == cls and s == "val")
        target = round(0.15 * n)
        assert target <= n_val < target + 6  # overshoot is under one patient (max 6)


def test_split_is_deterministic_and_order_free(split_data, tmp_path):
    _make_pool(tmp_path)
    pool = split_data.gather_pool(tmp_path)
    first = _assignment(split_data.plan_split(pool, 0.15, 42))
    shuffled = {cls: list(reversed(v)) for cls, v in pool.items()}
    assert _assignment(split_data.plan_split(shuffled, 0.15, 42)) == first
    assert _assignment(split_data.plan_split(pool, 0.15, 7)) != first


def test_apply_writes_marker_and_drops_weight_cache(split_data, tmp_path):
    _make_pool(tmp_path)
    (tmp_path / "class_weights.json").write_text("{}")
    assert not split_data.split_is_current(tmp_path)

    pool = split_data.gather_pool(tmp_path)
    plan = split_data.plan_split(pool, 0.15, 42)
    split_data.apply_plan(plan, tmp_path, split_data.split_spec(42, 0.15))

    assert split_data.split_is_current(tmp_path)
    assert not split_data.split_is_current(tmp_path, seed=7)
    assert not (tmp_path / "class_weights.json").exists()
    assert json.loads((tmp_path / "split.json").read_text())["seed"] == 42

    # re-running on the applied split moves nothing
    again = split_data.plan_split(split_data.gather_pool(tmp_path), 0.15, 42)
    for src, (split, cls) in again.items():
        assert src.parent == tmp_path / split / cls


@pytest.mark.parametrize("frac", [0.1, 0.3])
def test_val_frac_respected(split_data, tmp_path, frac):
    _make_pool(tmp_path)
    pool = split_data.gather_pool(tmp_path)
    plan = split_data.plan_split(pool, frac, 42)
    n_val = sum(1 for s, _ in plan.values() if s == "val")
    total = sum(len(v) for v in pool.values())
    assert n_val >= frac * total - 1
