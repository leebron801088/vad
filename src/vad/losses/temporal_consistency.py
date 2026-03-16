"""Temporal consistency and event-evolution losses."""

from __future__ import annotations

import torch
from torch import nn


class TemporalConsistencyLoss(nn.Module):
    """Encourage smooth temporal evolution and consistent delta dynamics."""

    def __init__(self, branch_alignment_weight: float = 0.5) -> None:
        super().__init__()
        self.branch_alignment_weight = branch_alignment_weight

    def forward(
        self,
        token_features: torch.Tensor,
        state_tokens: torch.Tensor,
        delta_tokens: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Penalize unstable temporal states and mismatched semantic deltas."""

        if token_features.shape[1] < 2:
            return token_features.new_tensor(0.0)

        smooth = (token_features[:, 1:] - token_features[:, :-1]).pow(2).mean(dim=-1)
        state_delta = state_tokens[:, 1:] - state_tokens[:, :-1]
        align = (state_delta - delta_tokens[:, 1:]).pow(2).mean(dim=-1)

        if valid_mask is not None:
            pair_mask = (valid_mask[:, 1:] & valid_mask[:, :-1]).float()
            smooth = (smooth * pair_mask).sum() / pair_mask.sum().clamp(min=1.0)
            align = (align * pair_mask).sum() / pair_mask.sum().clamp(min=1.0)
        else:
            smooth = smooth.mean()
            align = align.mean()

        return smooth + self.branch_alignment_weight * align
