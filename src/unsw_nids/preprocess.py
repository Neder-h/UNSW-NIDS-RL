"""Preprocessing utilities for UNSW-NB15 features."""
from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler


def build_preprocessor(
    df: pd.DataFrame,
    target_col: str = "attack_cat",
) -> tuple[ColumnTransformer, list[str], list[str]]:
    """Infer categorical/numeric columns and build a ColumnTransformer."""
    feature_df = df.drop(columns=[target_col], errors="ignore")
    categorical_cols = feature_df.select_dtypes(include="object").columns.tolist()
    numeric_cols = feature_df.select_dtypes(exclude="object").columns.tolist()

    numeric_pipeline = Pipeline(steps=[("scaler", StandardScaler())])
    categorical_pipeline = Pipeline(steps=[("ohe", OneHotEncoder(handle_unknown="ignore"))])

    transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return transformer, categorical_cols, numeric_cols


def ensure_dense(matrix: np.ndarray | np.generic) -> np.ndarray:
    """Convert possible sparse matrix output to a dense numpy array."""
    toarray = getattr(matrix, "toarray", None)
    if callable(toarray):
        return toarray()
    return np.asarray(matrix)


def fit_and_transform_splits(
    preprocessor: ColumnTransformer,
    x_train: pd.DataFrame,
    x_val: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    y_test: pd.Series,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    LabelEncoder,
    ColumnTransformer,
]:
    """Fit the preprocessor on training data and transform all splits."""
    x_train_transformed = preprocessor.fit_transform(x_train)
    x_val_transformed = preprocessor.transform(x_val)
    x_test_transformed = preprocessor.transform(x_test)

    x_train_arr = ensure_dense(x_train_transformed)
    x_val_arr = ensure_dense(x_val_transformed)
    x_test_arr = ensure_dense(x_test_transformed)

    label_encoder = LabelEncoder()
    y_train_arr = label_encoder.fit_transform(y_train)
    y_val_arr = label_encoder.transform(y_val)
    y_test_arr = label_encoder.transform(y_test)

    y_train_arr = np.asarray(y_train_arr, dtype=np.int64)
    y_val_arr = np.asarray(y_val_arr, dtype=np.int64)
    y_test_arr = np.asarray(y_test_arr, dtype=np.int64)

    print(
        "Transformed shapes ->",
        "train:",
        x_train_arr.shape,
        "val:",
        x_val_arr.shape,
        "test:",
        x_test_arr.shape,
    )
    print("Label encoder classes:", label_encoder.classes_)

    return (
        x_train_arr,
        x_val_arr,
        x_test_arr,
        y_train_arr,
        y_val_arr,
        y_test_arr,
        label_encoder,
        preprocessor,
    )
