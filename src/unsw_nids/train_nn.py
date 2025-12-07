"""Training pipeline for the UNSW-NB15 multi-class neural classifier."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import torch
from joblib import dump
from sklearn.metrics import classification_report
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LR,
    RANDOM_SEED,
    DataConfig,
    get_data_config,
    set_seed,
)
from .data_utils import load_unsw_nb15_dataframe, train_val_test_split
from .nn_models import build_multiclass_model
from .preprocess import build_preprocessor, fit_and_transform_splits


def _build_dataloader(
    features: np.ndarray, labels: np.ndarray, batch_size: int, shuffle: bool
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(features).float(), torch.from_numpy(labels).long()
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def _evaluate_loss(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> float:
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch_features, batch_labels in loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            outputs = model(batch_features)
            loss = criterion(outputs, batch_labels)
            total_loss += loss.item() * batch_features.size(0)
    return total_loss / len(loader.dataset)


def train_neural_network(
    *,
    data_config: Optional[DataConfig] = None,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    device: Optional[torch.device] = None,
    seed: int = RANDOM_SEED,
    model_dir: Path | str = Path("models"),
) -> Dict[str, Any]:
    """Load the data, train MultiClassNet, and evaluate on the test split."""
    set_seed(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = data_config or get_data_config()
    df = load_unsw_nb15_dataframe(config=config)
    x_train, x_val, x_test, y_train, y_val, y_test = (
        train_val_test_split(df, target_col=config.target_column_name)
    )

    train_frame = pd.concat([x_train, y_train.rename(config.target_column_name)], axis=1)
    preprocessor, _, _ = build_preprocessor(train_frame, target_col=config.target_column_name)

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

    train_loader = _build_dataloader(x_train_arr, y_train_arr, batch_size, shuffle=True)
    val_loader = _build_dataloader(x_val_arr, y_val_arr, batch_size, shuffle=False)
    test_loader = _build_dataloader(x_test_arr, y_test_arr, batch_size, shuffle=False)

    model = build_multiclass_model(
        input_dim=x_train_arr.shape[1], num_classes=len(label_encoder.classes_)
    )
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    history: Dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for batch_features, batch_labels in train_loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad()
            logits = model(batch_features)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch_features.size(0)
        train_loss = epoch_loss / len(train_loader.dataset)
        val_loss = _evaluate_loss(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        print(f"Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone().cpu() for k, v in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("Validation loss never improved; no model saved.")

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = model_dir / "best_nn.pt"
    preprocessor_path = model_dir / "preprocessor.joblib"
    encoder_path = model_dir / "label_encoder.joblib"
    dump(fitted_preprocessor, preprocessor_path)
    dump(label_encoder, encoder_path)
    torch.save(best_state, best_model_path)
    print(f"Saved best model (val_loss={best_val_loss:.4f}) to {best_model_path}")

    model.load_state_dict(best_state)
    model.eval()
    predictions, ground_truth = [], []
    with torch.no_grad():
        for batch_features, batch_labels in test_loader:
            batch_features = batch_features.to(device)
            logits = model(batch_features)
            predictions.append(logits.argmax(dim=1).cpu())
            ground_truth.append(batch_labels.long())
    pred_tensor = torch.cat(predictions).numpy()
    target_tensor = torch.cat(ground_truth).numpy()

    decoded_preds = label_encoder.inverse_transform(pred_tensor)
    decoded_targets = label_encoder.inverse_transform(target_tensor)
    report = classification_report(decoded_targets, decoded_preds)
    print("Test classification report:\n", report)

    metrics = {
        "best_val_loss": best_val_loss,
        "train_loss_curve": history["train_loss"],
        "val_loss_curve": history["val_loss"],
        "test_report": report,
        "target_classes": label_encoder.classes_.tolist(),
    }

    return {
        "model": model,
        "preprocessor": fitted_preprocessor,
        "label_encoder": label_encoder,
        "best_model_path": best_model_path,
        "metrics": metrics,
    }
