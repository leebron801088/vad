"""Self-supervised temporal prediction utilities."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(slots=True)
class TemporalPredictionOutput:
    """Outputs produced by the temporal predictor."""

    predicted_tokens: torch.Tensor
    prediction_error: torch.Tensor
    clip_prediction_error: torch.Tensor
    pair_valid_mask: torch.Tensor | None


class TemporalPredictor(nn.Module):
    """Predict the next token from the current token to expose abnormal transitions."""

    def __init__(self, embed_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(
        self,
        token_features: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> TemporalPredictionOutput:
        """Predict future tokens and return per-frame prediction errors."""

        predicted_tokens = F.normalize(self.network(token_features), dim=-1)
        batch_size, clip_len, _ = token_features.shape
        prediction_error = token_features.new_zeros(batch_size, clip_len)

        if clip_len < 2:
            clip_prediction_error = token_features.new_zeros(batch_size)
            return TemporalPredictionOutput(
                predicted_tokens=predicted_tokens,
                prediction_error=prediction_error,
                clip_prediction_error=clip_prediction_error,
                pair_valid_mask=None,
            )

        pair_error = 1.0 - F.cosine_similarity(predicted_tokens[:, :-1], token_features[:, 1:], dim=-1)
        prediction_error[:, 1:] = pair_error

        pair_valid_mask = None
        if valid_mask is not None:
            pair_valid_mask = valid_mask[:, 1:] & valid_mask[:, :-1]
            weights = pair_valid_mask.float()
            clip_prediction_error = (pair_error * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        else:
            clip_prediction_error = pair_error.mean(dim=1)

        return TemporalPredictionOutput(
            predicted_tokens=predicted_tokens,
            prediction_error=prediction_error,
            clip_prediction_error=clip_prediction_error,
            pair_valid_mask=pair_valid_mask,
        )
