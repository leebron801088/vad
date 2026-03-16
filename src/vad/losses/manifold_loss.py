"""Semantic manifold regularization losses."""

from __future__ import annotations

import torch
from torch import nn


class ManifoldRegularizationLoss(nn.Module):
    """Penalize residual distance from the normal semantic manifold."""

    def __init__(self, laplacian_weight: float = 0.1) -> None:
        super().__init__()
        self.laplacian_weight = laplacian_weight

    def forward(self, residual: torch.Tensor, laplacian_penalty: torch.Tensor | None = None) -> torch.Tensor:
        """Combine projection residual and optional Laplacian smoothing."""

        loss = residual.mean()
        if laplacian_penalty is not None:
            loss = loss + self.laplacian_weight * laplacian_penalty.mean()
        return loss
