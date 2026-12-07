"""Reusable helpers shared across the notebooks in this repo.

Installed as an editable package (via ``uv sync``), so notebooks just::

    from visualization import summary_graphics, show_confusion_matrix, reset_keras
    from visualization import colab_bootstrap, gradcam_heatmaps, show_gradcam

Implementation lives in the submodules (``colab``, ``plots``, ``gradcam``, ``datasets``,
``weights``, ``calibration``, ``results``); this module only re-exports the public API.
"""

from .calibration import apply_platt, apply_temperature, fit_platt, fit_temperature
from .colab import colab_bootstrap
from .gradcam import gradcam_heatmaps, show_gradcam
from .plots import (
    plot_binary_confusion_matrix,
    plot_confusion_matrix,
    reset_keras,
    show_confusion_matrix,
    summary_graphics,
)
from .results import binary_metrics, bootstrap_auc_ci, load_results, record_results
from .weights import class_weights, label_pos_weights

__all__ = [
    "colab_bootstrap",
    "gradcam_heatmaps",
    "show_gradcam",
    "reset_keras",
    "show_confusion_matrix",
    "plot_binary_confusion_matrix",
    "summary_graphics",
    "plot_confusion_matrix",
    "class_weights",
    "label_pos_weights",
    "fit_temperature",
    "apply_temperature",
    "fit_platt",
    "apply_platt",
    "binary_metrics",
    "bootstrap_auc_ci",
    "record_results",
    "load_results",
]
