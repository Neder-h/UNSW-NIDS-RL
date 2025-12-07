"""Dataset loading and splitting utilities for UNSW-NB15."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    DataConfig,
    RANDOM_SEED,
    TEST_SIZE,
    VAL_SIZE,
    get_data_config,
)


DEFAULT_DROP_COLS = ["id", "srcip", "dstip", "label"]


def load_unsw_nb15_dataframe(
    config: Optional[DataConfig] = None,
    usecols: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Load the UNSW-NB15 CSV into a DataFrame ready for splitting."""
    config = config or get_data_config()
    path: Path = config.csv_path()
    if not path.exists():
        raise FileNotFoundError(f"UNSW-NB15 CSV not found at {path}")
    df = pd.read_csv(path, usecols=usecols)
    df = df.drop(columns=[col for col in DEFAULT_DROP_COLS if col in df.columns], errors="ignore")
    if config.target_column_name not in df.columns:
        raise ValueError(
            f"Expected column '{config.target_column_name}' not present. Some UNSW-NB15 releases already include it; if yours does not, create `attack_cat` beforehand."
        )
    print(f"Loaded UNSW-NB15 CSV: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def train_val_test_split(
    df: pd.DataFrame,
    target_col: str = "attack_cat",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Return stratified train/val/test splits (64/16/20 overall).

    This function only splits; preprocessing should happen downstream.
    """
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' is missing from DataFrame.")

    train_val, test = train_test_split(
        df,
        test_size=TEST_SIZE,
        stratify=df[target_col],
        random_state=RANDOM_SEED,
    )
    train, val = train_test_split(
        train_val,
        test_size=VAL_SIZE,
        stratify=train_val[target_col],
        random_state=RANDOM_SEED,
    )

    print(
        f"Split shapes -> train: {train.shape}, val: {val.shape}, test: {test.shape} (targets kept in columns)."
    )

    return (
        train.drop(columns=[target_col]),
        val.drop(columns=[target_col]),
        test.drop(columns=[target_col]),
        train[target_col].reset_index(drop=True),
        val[target_col].reset_index(drop=True),
        test[target_col].reset_index(drop=True),
    )
