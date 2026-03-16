"""Abnormal text repulsion loss."""

from __future__ import annotations

import torch
from torch import nn


class AbnormalTextRepulsionLoss(nn.Module):
    """Push video embeddings away from abnormal text priors without using abnormal videos."""

    def __init__(self, margin: float = 0.1) -> None:
        super().__init__()
        self.margin = margin

    def forward(self, abnormal_similarity: torch.Tensor) -> torch.Tensor:
        """Penalize high similarity to abnormal prompts."""

        if abnormal_similarity.shape[-1] == 0:
            return abnormal_similarity.new_tensor(0.0)
        return torch.relu(abnormal_similarity - self.margin).mean()
