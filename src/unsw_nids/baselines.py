"""Classical ML baselines for the UNSW-NB15 multi-class task."""
from __future__ import annotations

from typing import Any, Dict

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

from .preprocess import build_preprocessor, fit_and_transform_splits


def train_random_forest_baseline(
    x_train: pd.DataFrame,
    x_val: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    y_test: pd.Series,
    target_col: str = "attack_cat",
    n_estimators: int = 200,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train a RandomForest baseline using the shared preprocessing pipeline."""
    train_frame = pd.concat([x_train, y_train.rename(target_col)], axis=1)
    preprocessor, categorical_cols, numeric_cols = build_preprocessor(
        train_frame, target_col=target_col
    )

    (
        x_train_arr,
        x_val_arr,
        x_test_arr,
        y_train_arr,
        y_val_arr,
        y_test_arr,
        label_encoder,
        fitted_preprocessor,
    ) = fit_and_transform_splits(
        preprocessor,
        x_train,
        x_val,
        x_test,
        y_train,
        y_val,
        y_test,
    )

    classifier = RandomForestClassifier(
        n_estimators=n_estimators,
        n_jobs=-1,
        random_state=random_state,
    )
    classifier.fit(x_train_arr, y_train_arr)

    val_preds = classifier.predict(x_val_arr)
    test_preds = classifier.predict(x_test_arr)

    metrics = {
        "val_report": classification_report(y_val_arr, val_preds),
        "test_report": classification_report(y_test_arr, test_preds),
        "test_confusion_matrix": confusion_matrix(y_test_arr, test_preds).tolist(),
        "test_preds": test_preds,
        "test_labels": y_test_arr,
        "categorical_columns": categorical_cols,
        "numeric_columns": numeric_cols,
    }

    print("RandomForest training complete. Metrics:", metrics["test_report"])

    return {
        "model": classifier,
        "preprocessor": fitted_preprocessor,
        "label_encoder": label_encoder,
        "metrics": metrics,
    }


try:
    from xgboost import XGBClassifier

    def build_xgboost_pipeline() -> XGBClassifier:
        return XGBClassifier(use_label_encoder=False, eval_metric="mlogloss", verbosity=0)

except ImportError:  # pragma: no cover - optional dependency
    XGBClassifier = None
    build_xgboost_pipeline = lambda: None  # type: ignore[assignment]
