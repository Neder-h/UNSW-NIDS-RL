"""High-level CLI for training classical baselines on UNSW-NB15."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

from joblib import dump

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from unsw_nids.baselines import train_random_forest_baseline
from unsw_nids.config import DataConfig, get_data_config, set_seed
from unsw_nids.data_utils import load_unsw_nb15_dataframe, train_val_test_split
from unsw_nids.eval_utils import plot_normalized_confusion_matrix


def main() -> None:
    """Parse CLI args, train the RandomForest baseline, and persist the result."""
    parser = argparse.ArgumentParser(description="Train classical baselines on UNSW-NB15.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional full path to UNSW_NB15_full.csv (otherwise uses default config).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models"),
        help="Directory to persist the trained baseline artifact.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic splits and training.",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    config = get_data_config()
    if args.dataset is not None:
        dataset_path = args.dataset.expanduser().resolve()
        config = DataConfig(data_dir=dataset_path.parent, dataset_name=dataset_path.name)

    df = load_unsw_nb15_dataframe(config=config)
    x_train, x_val, x_test, y_train, y_val, y_test = train_val_test_split(df)

    baseline_result = train_random_forest_baseline(
        x_train,
        x_val,
        x_test,
        y_train,
        y_val,
        y_test,
    )

    print("Validation metrics:\n", baseline_result["metrics"]["val_report"])
    print("Test metrics:\n", baseline_result["metrics"]["test_report"])

    label_encoder = baseline_result["label_encoder"]
    test_preds = baseline_result["metrics"]["test_preds"]
    test_labels = baseline_result["metrics"]["test_labels"]
    decoded_preds = label_encoder.inverse_transform(test_preds)
    decoded_true = label_encoder.inverse_transform(test_labels)

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    fig, _ = plot_normalized_confusion_matrix(
        decoded_true, decoded_preds, labels=label_encoder.classes_
    )
    confusion_path = reports_dir / "confusion_matrix_rf.png"
    fig.savefig(confusion_path, dpi=300, bbox_inches="tight")
    print(f"Saved RandomForest confusion matrix to {confusion_path}")
    plt.close(fig)

    args.model_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = args.model_dir / "random_forest_baseline.joblib"
    dump(baseline_result, artifact_path)
    print(f"Saved baseline artifact to {artifact_path}")


if __name__ == "__main__":
    main()
