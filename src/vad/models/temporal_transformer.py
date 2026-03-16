"""Temporal transformer modules."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class TemporalTransformerEncoder(nn.Module):
    """Temporal transformer for framewise semantic state modeling."""

    def __init__(
        self,
        embed_dim: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
        max_len: int,
    ) -> None:
        super().__init__()
        self.position_embedding = nn.Parameter(torch.randn(1, max_len, embed_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, features: torch.Tensor, valid_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Encode framewise features into contextualized tokens and a pooled clip embedding."""

        num_frames = features.shape[1]
        positioned = features + self.position_embedding[:, :num_frames]
        padding_mask = None
        if valid_mask is not None:
            padding_mask = ~valid_mask.bool()
        encoded = self.encoder(positioned, src_key_padding_mask=padding_mask)
        encoded = self.norm(encoded)
        if valid_mask is None:
            pooled = encoded.mean(dim=1)
        else:
            weights = valid_mask.float().unsqueeze(-1)
            pooled = (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        zeros = torch.zeros(encoded.shape[:2], device=encoded.device, dtype=encoded.dtype)
        return {
            "token_features": encoded,
            "pooled": pooled,
            "state_tokens": encoded,
            "delta_tokens": torch.zeros_like(encoded),
            "token_evolution_score": zeros,
            "evolution_score": zeros.mean(dim=1),
        }


def build_temporal_transformer(config: dict[str, Any], embed_dim: int) -> TemporalTransformerEncoder:
    """Factory for the base temporal transformer."""

    temporal_cfg = config["model"]["temporal"]
    return TemporalTransformerEncoder(
        embed_dim=embed_dim,
        num_layers=int(temporal_cfg["num_layers"]),
        num_heads=int(temporal_cfg["num_heads"]),
        dropout=float(temporal_cfg["dropout"]),
        max_len=int(temporal_cfg["max_len"]),
    )
