"""Neural network architectures for multi-class tabular classification."""
from __future__ import annotations

import torch
import torch.nn as nn


class MultiClassNet(nn.Module):
    """Flexible feedforward model expecting tabular inputs."""

    def __init__(self, input_dim: int, num_classes: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return raw logits; softmax handled externally in loss/eval."""
        return self.body(features)


def build_multiclass_model(input_dim: int, num_classes: int) -> nn.Module:
    """Factory for a new MultiClassNet instance."""
    return MultiClassNet(input_dim=input_dim, num_classes=num_classes)
