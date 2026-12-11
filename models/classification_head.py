"""Modular classification head shared across standalone and fused architectures."""

from __future__ import annotations

import torch
import torch.nn as nn


class FusionClassificationHead(nn.Module):
    """Normalized MLP head mapping concatenated branch vectors to binary logits."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, fused_features: torch.Tensor) -> torch.Tensor:
        return self.net(fused_features)
