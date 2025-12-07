"""Script that evaluates the saved PyTorch neural model."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from unsw_nids.config import DataConfig, get_data_config
from unsw_nids.data_utils import load_unsw_nb15_dataframe, train_val_test_split
from unsw_nids.eval_utils import (
    classification_report_summary,
    compute_aggregate_metrics,
    plot_normalized_confusion_matrix,
)
from unsw_nids.nn_models import build_multiclass_model
from unsw_nids.preprocess import ensure_dense


def main() -> None:
    """Evaluate the stored PyTorch NN checkpoint against the held-out test split."""
    parser = argparse.ArgumentParser(description="Evaluate the saved PyTorch NN checkpoint.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional full path to UNSW_NB15_full.csv (otherwise uses config defaults).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models"),
        help="Directory containing the saved checkpoint and preprocessing artifacts.",
    )
    parser.add_argument(
        "--confusion-plot",
        type=Path,
        default=Path("reports/confusion_matrix_mlp.png"),
        help="Destination path for the confusion matrix figure.",
    )
    args = parser.parse_args()

    config = get_data_config()
    if args.dataset is not None:
        config = DataConfig(data_dir=args.dataset.parent, dataset_name=args.dataset.name)

    df = load_unsw_nb15_dataframe(config=config)
    x_train, x_val, x_test, y_train, y_val, y_test = (
        train_val_test_split(df, target_col=config.target_column_name)
    )

    model_dir = args.model_dir
    preprocessor_path = model_dir / "preprocessor.joblib"
    label_encoder_path = model_dir / "label_encoder.joblib"
    best_model_path = model_dir / "best_nn.pt"

    if not (preprocessor_path.exists() and label_encoder_path.exists() and best_model_path.exists()):
        raise FileNotFoundError("Missing saved model artifacts. Run `scripts/train_nn.py` first.")

    preprocessor = joblib.load(preprocessor_path)
    label_encoder = joblib.load(label_encoder_path)

    x_test_arr = ensure_dense(preprocessor.transform(x_test))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_multiclass_model(
        input_dim=x_test_arr.shape[1], num_classes=len(label_encoder.classes_)
    )
    state_dict = torch.load(best_model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    with torch.no_grad():
        features = torch.from_numpy(x_test_arr).float().to(device)
        logits = model(features)
        preds = logits.argmax(dim=1).cpu().numpy()

    true_labels = y_test.to_numpy()
    encoded_true = label_encoder.transform(true_labels)
    decoded_preds = label_encoder.inverse_transform(preds)
    decoded_true = label_encoder.inverse_transform(encoded_true)

    _, report_str = classification_report_summary(decoded_true, decoded_preds)
    aggregated = compute_aggregate_metrics(decoded_true, decoded_preds)

    print("Test set classification report:")
    print(report_str)
    print("Aggregate metrics:")
    for key, value in aggregated.items():
        print(f"  {key}: {value:.4f}")

    plot_path = args.confusion_plot
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, _ = plot_normalized_confusion_matrix(
        decoded_true, decoded_preds, labels=label_encoder.classes_
    )
    fig.savefig(plot_path, bbox_inches="tight")
    print(f"Saved confusion matrix to {plot_path}")


if __name__ == "__main__":
    main()
