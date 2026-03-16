"""Event evolution temporal modeling."""

from __future__ import annotations

import torch
from torch import nn

from .temporal_transformer import TemporalTransformerEncoder


class EventEvolutionEncoder(nn.Module):
    """Dual-branch temporal encoder with semantic-state and delta branches."""

    def __init__(
        self,
        embed_dim: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
        max_len: int,
    ) -> None:
        super().__init__()
        self.state_branch = TemporalTransformerEncoder(
            embed_dim=embed_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
            max_len=max_len,
        )
        self.delta_branch = TemporalTransformerEncoder(
            embed_dim=embed_dim,
            num_layers=max(1, num_layers - 1),
            num_heads=num_heads,
            dropout=dropout,
            max_len=max_len,
        )
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.Sigmoid(),
        )
        self.output_norm = nn.LayerNorm(embed_dim)

    def forward(self, features: torch.Tensor, valid_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Encode features with state and delta branches and fuse them."""

        delta = torch.zeros_like(features)
        delta[:, 1:] = features[:, 1:] - features[:, :-1]
        state_outputs = self.state_branch(features, valid_mask=valid_mask)
        delta_outputs = self.delta_branch(delta, valid_mask=valid_mask)

        gate = self.gate(torch.cat([state_outputs["token_features"], delta_outputs["token_features"]], dim=-1))
        fused_tokens = self.output_norm(
            gate * state_outputs["token_features"] + (1.0 - gate) * delta_outputs["token_features"]
        )

        if valid_mask is None:
            pooled = fused_tokens.mean(dim=1)
        else:
            weights = valid_mask.float().unsqueeze(-1)
            pooled = (fused_tokens * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)

        token_evolution_score = (state_outputs["token_features"] - delta_outputs["token_features"]).pow(2).mean(dim=-1)
        if valid_mask is not None:
            token_evolution_score = token_evolution_score * valid_mask.float()

        return {
            "token_features": fused_tokens,
            "pooled": pooled,
            "state_tokens": state_outputs["token_features"],
            "delta_tokens": delta_outputs["token_features"],
            "token_evolution_score": token_evolution_score,
            "evolution_score": token_evolution_score.mean(dim=1),
        }
