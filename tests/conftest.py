"""Load the modules under test straight from their files.

Importing the ``visualization`` package runs its ``__init__``, which pulls in TensorFlow for
the Colab and Grad-CAM helpers. The modules tested here only need numpy, scipy, and
scikit-learn, so loading them by path keeps the test run light enough for CI without
installing TensorFlow. ``split_data.py`` lives in a hyphenated study directory, which is
not importable as a package, so it is loaded the same way.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def results():
    return _load("_results", ROOT / "src/visualization/results.py")


@pytest.fixture(scope="session")
def calibration():
    return _load("_calibration", ROOT / "src/visualization/calibration.py")


@pytest.fixture(scope="session")
def split_data():
    return _load("_split_data", ROOT / "chest-x-ray-images-pneumonia/split_data.py")
