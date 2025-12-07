"""Extract and visualize feature importance from trained Random Forest model."""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from unsw_nids.data_utils import load_unsw_nb15_dataframe, train_val_test_split
from unsw_nids.preprocess import build_preprocessor


def extract_feature_names(preprocessor) -> list[str]:
    """Extract feature names from ColumnTransformer preprocessor."""
    feature_names = []

    numeric_features = preprocessor.transformers_[0][2]
    feature_names.extend(numeric_features)

    categorical_transformer = preprocessor.named_transformers_["cat"]
    categorical_features = preprocessor.transformers_[1][2]
    ohe = categorical_transformer.named_steps["ohe"]

    for cat_feat, categories in zip(categorical_features, ohe.categories_):
        feature_names.extend([f"{cat_feat}_{cat}" for cat in categories])

    return feature_names


def main() -> None:
    """Extract feature importances and create visualization."""
    print("Extracting feature importance from Random Forest model...")

    # Load RF model
    model_dir = Path("models")
    rf_artifact = joblib.load(model_dir / "random_forest_baseline.joblib")
    rf_model = rf_artifact["model"]
    preprocessor = rf_artifact["preprocessor"]

    print(f"Model has {len(rf_model.feature_importances_)} features")

    # Extract feature names
    feature_names = extract_feature_names(preprocessor)
    print(f"Extracted {len(feature_names)} feature names")

    # Get importances
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)

    # Get top 20 features
    top_n = 20
    top_indices = indices[-top_n:]
    top_features = [feature_names[i] for i in top_indices]
    top_importances = importances[top_indices]

    # Create visualization
    fig, ax = plt.subplots(figsize=(12, 8))

    y_pos = np.arange(len(top_features))
    ax.barh(y_pos, top_importances, color="steelblue")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_features, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Feature Importance", fontsize=12)
    ax.set_title("Top 20 Features - Random Forest Model", fontsize=14, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    # Add value labels
    for i, v in enumerate(top_importances):
        ax.text(v + 0.001, i, f"{v:.4f}", va="center", fontsize=9)

    plt.tight_layout()

    # Save figure
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(reports_dir / "feature_importance.png", dpi=300, bbox_inches="tight")
    print(f"Saved feature importance plot to reports/feature_importance.png")

    # Print summary
    print("\nTop 10 Most Important Features:")
    print("-" * 50)
    for i, (feat, imp) in enumerate(zip(top_features[-10:][::-1], top_importances[-10:][::-1]), 1):
        print(f"{i:2d}. {feat:30s} - {imp:.6f}")

    # Total importance of top 20
    total_importance = sum(top_importances)
    print(f"\nTop 20 features account for {total_importance*100:.1f}% of total importance")

    plt.close()


if __name__ == "__main__":
    main()
