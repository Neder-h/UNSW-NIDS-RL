"""High-level helpers for the UNSW-NB15 NIDS package."""

from .config import get_data_config, set_seed
from .data_utils import load_unsw_nb15_dataframe, train_val_test_split
from .preprocess import build_preprocessor, fit_and_transform_splits
from .baselines import train_random_forest_baseline
from .nn_models import MultiClassNet, build_multiclass_model
from .train_nn import train_neural_network
from .eval_utils import classification_report_summary, compute_aggregate_metrics

__all__ = [
    "get_data_config",
    "set_seed",
    "load_unsw_nb15_dataframe",
    "train_val_test_split",
    "build_preprocessor",
    "fit_and_transform_splits",
    "train_random_forest_baseline",
    "MultiClassNet",
    "build_multiclass_model",
    "train_neural_network",
    "classification_report_summary",
    "compute_aggregate_metrics",
]
