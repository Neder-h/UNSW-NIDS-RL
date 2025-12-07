"""CLI entry point for training the PyTorch multi-class model."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from unsw_nids.config import DataConfig, get_data_config
from unsw_nids.train_nn import train_neural_network


def main() -> None:
    """Parse arguments and kick off neural network training."""
    parser = argparse.ArgumentParser(description="Train the PyTorch NIDS classifier.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional path to UNSW_NB15_full.csv (defaults from config if omitted).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models"),
        help="Directory to save the best neural network checkpoint.",
    )
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size for DataLoader.")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate for Adam optimizer.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    args = parser.parse_args()

    config = get_data_config()
    if args.dataset is not None:
        config = DataConfig(data_dir=args.dataset.parent, dataset_name=args.dataset.name)

    result = train_neural_network(
        data_config=config,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        model_dir=args.model_dir,
    )

    metrics = result["metrics"]
    print("Neural network training summary:")
    print(f"  Validation loss (best): {metrics['best_val_loss']:.4f}")
    print("  Test classification report:")
    print(metrics["test_report"])


if __name__ == "__main__":
    main()
