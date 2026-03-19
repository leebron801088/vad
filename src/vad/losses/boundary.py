"""Stable tangent-boundary losses."""

from __future__ import annotations

import torch
from torch import nn


def _masked_mean(values: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Compute a mean over valid positions when a mask is provided."""

    if valid_mask is None:
        return values.mean()
    weights = valid_mask.float()
    return (values * weights).sum() / weights.sum().clamp(min=1.0)


class StableBoundaryLoss(nn.Module):
    """Keep normal tokens inside compact, confident, and diverse tangent charts."""

    def __init__(
        self,
        token_weight: float = 0.5,
        overflow_weight: float = 1.0,
        diversity_weight: float = 0.1,
        entropy_weight: float = 0.02,
    ) -> None:
        super().__init__()
        self.token_weight = token_weight
        self.overflow_weight = overflow_weight
        self.diversity_weight = diversity_weight
        self.entropy_weight = entropy_weight

    def forward(
        self,
        clip_boundary_residual: torch.Tensor,
        token_boundary_residual: torch.Tensor,
        clip_boundary_overflow: torch.Tensor,
        token_boundary_overflow: torch.Tensor,
        assignment_entropy: torch.Tensor,
        chart_diversity: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Penalize residual drift, radius overflow, and unstable chart usage on normal data."""

        clip_loss = clip_boundary_residual.mean()
        token_loss = _masked_mean(token_boundary_residual, valid_mask=valid_mask)
        clip_overflow = clip_boundary_overflow.mean()
        token_overflow = _masked_mean(token_boundary_overflow, valid_mask=valid_mask)
        entropy_loss = assignment_entropy.mean()
        return (
            clip_loss
            + self.token_weight * token_loss
            + self.overflow_weight * (clip_overflow + self.token_weight * token_overflow)
            + self.entropy_weight * entropy_loss
            + self.diversity_weight * chart_diversity
        )


class BoundaryTransportLoss(nn.Module):
    """Keep normal trajectories predictable inside stable tangent charts."""

    def __init__(self, token_weight: float = 0.5, switch_weight: float = 0.25) -> None:
        super().__init__()
        self.token_weight = token_weight
        self.switch_weight = switch_weight

    def forward(
        self,
        clip_transport_error: torch.Tensor,
        token_transport_error: torch.Tensor,
        clip_chart_switch: torch.Tensor,
        token_chart_switch: torch.Tensor,
        pair_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Penalize transport prediction error and excessive chart switching."""

        if pair_valid_mask is not None and token_transport_error.shape[1] == pair_valid_mask.shape[1] + 1:
            token_transport = token_transport_error[:, 1:]
            token_switch = token_chart_switch[:, 1:]
            token_mask = pair_valid_mask
        else:
            token_transport = token_transport_error
            token_switch = token_chart_switch
            token_mask = pair_valid_mask

        clip_loss = clip_transport_error.mean()
        token_loss = _masked_mean(token_transport, valid_mask=token_mask)
        clip_switch = clip_chart_switch.mean()
        token_switch_loss = _masked_mean(token_switch, valid_mask=token_mask)
        return clip_loss + self.token_weight * token_loss + self.switch_weight * (
            clip_switch + self.token_weight * token_switch_loss
        )
