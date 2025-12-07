"""Configuration helpers and constants for the UNSW-NB15 pipeline."""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

DEFAULT_DATA_DIR = Path("data/raw")
DEFAULT_DATASET_FILE = "UNSW_NB15_full.csv"

RANDOM_SEED = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.2
DEFAULT_BATCH_SIZE = 256
DEFAULT_LR = 1e-3
DEFAULT_EPOCHS = 15


@dataclass(frozen=True)
class DataConfig:
    """Simple container for locating the UNSW-NB15 CSV file."""

    data_dir: Path = DEFAULT_DATA_DIR
    dataset_name: str = DEFAULT_DATASET_FILE
    target_column_name: str = "attack_cat"

    def csv_path(self) -> Path:
        """Return the absolute path to the configured dataset CSV."""
        return (self.data_dir / self.dataset_name).expanduser().resolve()


def get_data_config(data_dir: str | Path | None = None) -> DataConfig:
    """Return a `DataConfig`, optionally overriding the data directory."""
    if data_dir is not None:
        return DataConfig(data_dir=Path(data_dir))
    return DataConfig()


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Set primary random seeds to make experiments reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
