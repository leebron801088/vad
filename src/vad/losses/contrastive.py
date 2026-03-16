"""Contrastive learning losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class MultiPositiveInfoNCELoss(nn.Module):
    """Multi-positive InfoNCE loss using soft semantic assignments as targets."""

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, similarity: torch.Tensor, target_distribution: torch.Tensor) -> torch.Tensor:
        """Compute weighted InfoNCE from similarity logits and a prompt distribution."""

        if similarity.shape[-1] == 0:
            return similarity.new_tensor(0.0)
        targets = target_distribution / target_distribution.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        log_probs = F.log_softmax(similarity / self.temperature, dim=-1)
        return -(targets * log_probs).sum(dim=-1).mean()
