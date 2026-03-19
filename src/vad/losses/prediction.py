"""Temporal prediction losses."""

from __future__ import annotations

import torch
from torch import nn

from .normality import _masked_mean


class TemporalPredictionLoss(nn.Module):
    """Reduce future-token prediction error on normal sequences."""

    def __init__(self, token_weight: float = 0.5) -> None:
        super().__init__()
        self.token_weight = token_weight

    def forward(
        self,
        clip_prediction_error: torch.Tensor,
        token_prediction_error: torch.Tensor,
        pair_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Minimize clip-level and frame-level prediction error on normal clips."""

        clip_loss = clip_prediction_error.mean()
        if token_prediction_error.shape[1] < 2:
            token_loss = token_prediction_error.new_tensor(0.0)
        else:
            token_loss = _masked_mean(token_prediction_error[:, 1:], valid_mask=pair_valid_mask)
        return clip_loss + self.token_weight * token_loss
