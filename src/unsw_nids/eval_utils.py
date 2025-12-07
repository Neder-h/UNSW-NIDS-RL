"""Evaluation helpers that produce metrics and visualizations."""
from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report as sk_classification_report,
    confusion_matrix,
    f1_score,
)


def classification_report_summary(
    y_true: Sequence[Any], y_pred: Sequence[Any]
) -> Tuple[Dict[str, Any], str]:
    """Return both the numeric dict and formatted string for sklearn's report."""
    report_dict = sk_classification_report(y_true, y_pred, output_dict=True)
    report_str = sk_classification_report(y_true, y_pred)
    return report_dict, report_str


def compute_confusion_matrix(
    y_true: Sequence[Any], y_pred: Sequence[Any], labels: Sequence[str]
) -> Tuple[plt.Figure, plt.Axes]:
    """Plot a confusion matrix for the provided labels and return the Matplotlib figure/axes pair."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title("Confusion Matrix")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    return fig, ax


def plot_normalized_confusion_matrix(
    y_true: Sequence[Any], y_pred: Sequence[Any], labels: Sequence[str]
) -> Tuple[plt.Figure, plt.Axes]:
    """Return a normalized confusion matrix figure where each row sums to 1."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    normalized = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(normalized, interpolation="nearest", cmap=plt.cm.Blues, vmin=0.0, vmax=1.0)
    ax.set_title("Normalized Confusion Matrix")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")

    for i in range(normalized.shape[0]):
        for j in range(normalized.shape[1]):
            value = normalized[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value > 0.5 else "black",
            )
    fig.tight_layout()
    return fig, ax


def compute_aggregate_metrics(
    y_true: Sequence[Any], y_pred: Sequence[Any]
) -> Dict[str, float]:
    """Return accuracy plus macro/micro F1-scores for quick reporting."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_micro": f1_score(y_true, y_pred, average="micro"),
    }


def plot_feature_importance_rf(
    rf: Any, feature_names: Sequence[str], top_k: int = 20
) -> Tuple[plt.Figure, plt.Axes]:
    """Plot the top_k RandomForest features sorted by importance."""
    importances = np.asarray(rf.feature_importances_)
    names = np.asarray(feature_names)
    if importances.shape[0] != names.shape[0]:
        raise ValueError("Number of feature names must match rf.feature_importances_.")

    top_k = min(top_k, importances.shape[0])
    indices = np.argsort(importances)[-top_k:][::-1]
    ordered_names = names[indices]
    ordered_values = importances[indices]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(len(ordered_names)), ordered_values, color="teal")
    ax.set_yticks(range(len(ordered_names)))
    ax.set_yticklabels(ordered_names)
    ax.invert_yaxis()
    ax.set_xlabel("Feature importance")
    ax.set_title("Top RandomForest Feature Importances")
    for i, value in enumerate(ordered_values):
        ax.text(value + 0.001, i, f"{value:.3f}", va="center")
    fig.tight_layout()
    return fig, ax
