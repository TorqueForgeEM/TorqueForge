"""FEMM 5 coupling: model building (FEMM-independent) and solving via pyfemm-qt."""

from .locate import configure_femm_dir
from .model import SUPPORTED_TYPES, FemmModel, Symmetry, build_model, model_symmetry
from .settings import EXCITATION_PARAMS, FEMM_PARAMS, WINDING_PARAMS, default_values

configure_femm_dir()  # before anything looks for FEMM: the separately installed FEMM 5

__all__ = [
    "EXCITATION_PARAMS",
    "FEMM_PARAMS",
    "SUPPORTED_TYPES",
    "WINDING_PARAMS",
    "FemmModel",
    "Symmetry",
    "build_model",
    "default_values",
    "model_symmetry",
]
