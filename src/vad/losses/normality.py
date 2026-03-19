"""Normal-only training losses."""

from __future__ import annotations

import torch
from torch import nn


def _masked_mean(values: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Compute a mean over valid positions when a mask is provided."""

    if valid_mask is None:
        return values.mean()

    weights = valid_mask.float()
    return (values * weights).sum() / weights.sum().clamp(min=1.0)


class NormalityMaximizationLoss(nn.Module):
    """Push normal training clips toward high normality scores."""

    def __init__(self, token_weight: float = 0.5) -> None:
        super().__init__()
        self.token_weight = token_weight

    def forward(
        self,
        clip_normality: torch.Tensor,
        token_normality: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encourage clip-level and token-level normality to approach one."""

        clip_loss = (1.0 - clip_normality).mean()
        token_loss = _masked_mean(1.0 - token_normality, valid_mask=valid_mask)
        return clip_loss + self.token_weight * token_loss


class SemanticSeparationLoss(nn.Module):
    """Enforce a margin between normal and abnormal text affinities."""

    def __init__(self, margin: float = 0.2, token_weight: float = 0.5) -> None:
        super().__init__()
        self.margin = margin
        self.token_weight = token_weight

    def forward(
        self,
        clip_normality: torch.Tensor,
        clip_abnormality: torch.Tensor,
        token_normality: torch.Tensor,
        token_abnormality: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Keep normal affinity above abnormal affinity on normal training clips."""

        clip_gap = clip_normality - clip_abnormality
        clip_loss = torch.relu(self.margin - clip_gap).mean()

        token_gap = token_normality - token_abnormality
        token_loss = _masked_mean(torch.relu(self.margin - token_gap), valid_mask=valid_mask)
        return clip_loss + self.token_weight * token_loss


class AnomalySuppressionLoss(nn.Module):
    """Directly suppress anomaly scores on normal-only training clips."""

    def __init__(self, token_weight: float = 0.5) -> None:
        super().__init__()
        self.token_weight = token_weight

    def forward(
        self,
        clip_anomaly: torch.Tensor,
        frame_anomaly: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Reduce clip-level and frame-level anomaly scores on normal data."""

        clip_loss = clip_anomaly.mean()
        frame_loss = _masked_mean(frame_anomaly, valid_mask=valid_mask)
        return clip_loss + self.token_weight * frame_loss
