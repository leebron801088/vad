"""Prototype-memory losses."""

from __future__ import annotations

import torch
from torch import nn

from .normality import _masked_mean


class PrototypeCompactnessLoss(nn.Module):
    """Pull normal video embeddings toward the learned normal prototype bank."""

    def __init__(self, token_weight: float = 0.5, diversity_weight: float = 0.1) -> None:
        super().__init__()
        self.token_weight = token_weight
        self.diversity_weight = diversity_weight

    def forward(
        self,
        clip_residual: torch.Tensor,
        token_residual: torch.Tensor,
        prototype_diversity: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Minimize prototype residuals while keeping prototypes diverse."""

        clip_loss = clip_residual.mean()
        token_loss = _masked_mean(token_residual, valid_mask=valid_mask)
        return clip_loss + self.token_weight * token_loss + self.diversity_weight * prototype_diversity
