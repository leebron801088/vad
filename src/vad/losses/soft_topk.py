"""Soft Top-K semantic assignment losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class SoftTopKLoss(nn.Module):
    """KL loss that keeps semantic assignments aligned with sparse Top-K targets."""

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, similarity: torch.Tensor, target_distribution: torch.Tensor) -> torch.Tensor:
        """Match similarity-induced distributions to the soft Top-K target distribution."""

        if similarity.shape[-1] == 0:
            return similarity.new_tensor(0.0)
        target = target_distribution / target_distribution.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        log_probs = F.log_softmax(similarity / self.temperature, dim=-1)
        return F.kl_div(log_probs, target.detach(), reduction="batchmean")
