"""Stable tangent-boundary construction for normal-only video anomaly detection."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(slots=True)
class StableBoundaryOutput:
    """Outputs of the stable tangent-boundary module."""

    assignment_logits: torch.Tensor
    assignment: torch.Tensor
    hard_assignment: torch.Tensor
    tangent_coordinates: torch.Tensor
    projection: torch.Tensor
    token_boundary_residual: torch.Tensor
    clip_boundary_residual: torch.Tensor
    token_boundary_overflow: torch.Tensor
    clip_boundary_overflow: torch.Tensor
    token_transport_error: torch.Tensor
    clip_transport_error: torch.Tensor
    token_chart_switch: torch.Tensor
    clip_chart_switch: torch.Tensor
    assignment_entropy: torch.Tensor
    chart_diversity: torch.Tensor
    pair_valid_mask: torch.Tensor | None


class StableTangentBoundary(nn.Module):
    """Learn local tangent charts and stable normal boundaries from normal-only sequences."""

    def __init__(
        self,
        embed_dim: int,
        num_charts: int,
        tangent_dim: int,
        assignment_temperature: float,
        radius_init: float,
        chart_momentum: float,
        diversity_margin: float,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_charts = num_charts
        self.tangent_dim = tangent_dim
        self.assignment_temperature = assignment_temperature
        self.chart_momentum = chart_momentum
        self.diversity_margin = diversity_margin

        self.chart_centers = nn.Parameter(torch.randn(num_charts, embed_dim))
        self.chart_basis = nn.Parameter(torch.randn(num_charts, embed_dim, tangent_dim))
        self.chart_radius = nn.Parameter(torch.full((num_charts,), float(radius_init)).log())
        self.transport_matrix = nn.Parameter(torch.eye(tangent_dim).unsqueeze(0).repeat(num_charts, 1, 1))
        self.transport_bias = nn.Parameter(torch.zeros(num_charts, tangent_dim))
        self.center_refiner = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        nn.init.normal_(self.chart_centers, std=0.02)
        nn.init.normal_(self.chart_basis, std=0.02)

    def _orthonormal_basis(self) -> torch.Tensor:
        """Return orthonormal tangent bases for all charts."""

        basis = []
        for chart_index in range(self.num_charts):
            q, _ = torch.linalg.qr(self.chart_basis[chart_index], mode="reduced")
            basis.append(q[:, : self.tangent_dim])
        return torch.stack(basis, dim=0)

    def _chart_diversity(self, centers: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
        """Encourage charts to represent different normal regions and tangents."""

        center_similarity = centers @ centers.transpose(0, 1)
        basis_overlap = torch.einsum("kdr,jdr->kj", basis, basis) / float(self.tangent_dim)
        eye = torch.eye(self.num_charts, device=centers.device, dtype=torch.bool)
        center_penalty = torch.relu(center_similarity.masked_fill(eye, 0.0) - self.diversity_margin).mean()
        basis_penalty = torch.relu(basis_overlap.abs().masked_fill(eye, 0.0) - self.diversity_margin).mean()
        return center_penalty + basis_penalty

    def forward(
        self,
        token_features: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> StableBoundaryOutput:
        """Project token sequences into stable tangent charts and score boundary violations."""

        batch_size, clip_len, embed_dim = token_features.shape
        flat_tokens = token_features.reshape(batch_size * clip_len, embed_dim)

        centers = F.normalize(self.chart_centers + self.center_refiner(self.chart_centers), dim=-1)
        basis = self._orthonormal_basis()
        radius = F.softplus(self.chart_radius) + 1e-4

        assignment_logits = (flat_tokens @ centers.transpose(0, 1)) / self.assignment_temperature
        assignment = F.softmax(assignment_logits, dim=-1)
        hard_assignment = assignment.argmax(dim=-1)

        centered = flat_tokens[:, None, :] - centers[None, :, :]
        tangent_coordinates = torch.einsum("nkd,kdr->nkr", centered, basis)
        tangent_projection = torch.einsum("nkr,kdr->nkd", tangent_coordinates, basis)
        residual_vector = centered - tangent_projection
        boundary_residual = residual_vector.pow(2).mean(dim=-1)

        coordinate_norm = torch.linalg.norm(tangent_coordinates, dim=-1)
        boundary_overflow = torch.relu(coordinate_norm / radius.unsqueeze(0) - 1.0)

        weighted_residual = (assignment * boundary_residual).sum(dim=-1).reshape(batch_size, clip_len)
        weighted_overflow = (assignment * boundary_overflow).sum(dim=-1).reshape(batch_size, clip_len)
        projection = (centers[None, :, :] + tangent_projection) * assignment.unsqueeze(-1)
        projection = projection.sum(dim=1).reshape(batch_size, clip_len, embed_dim)
        projection = F.normalize(projection, dim=-1)

        assignment_seq = assignment.reshape(batch_size, clip_len, self.num_charts)
        coordinates_seq = tangent_coordinates.reshape(batch_size, clip_len, self.num_charts, self.tangent_dim)

        token_transport_error = token_features.new_zeros(batch_size, clip_len)
        token_chart_switch = token_features.new_zeros(batch_size, clip_len)
        pair_valid_mask = None
        if clip_len >= 2:
            predicted_next = torch.einsum("btkd,kde->btke", coordinates_seq[:, :-1], self.transport_matrix)
            predicted_next = predicted_next + self.transport_bias.unsqueeze(0).unsqueeze(0)
            actual_next = coordinates_seq[:, 1:]
            chart_weight = torch.sqrt((assignment_seq[:, :-1] * assignment_seq[:, 1:]).clamp(min=1e-8))
            transport_error = ((predicted_next - actual_next).pow(2).mean(dim=-1) * chart_weight).sum(dim=-1)
            chart_switch = (assignment_seq[:, 1:] - assignment_seq[:, :-1]).abs().sum(dim=-1)
            if valid_mask is not None:
                pair_valid_mask = valid_mask[:, 1:] & valid_mask[:, :-1]
                token_transport_error[:, 1:] = transport_error * pair_valid_mask.float()
                token_chart_switch[:, 1:] = chart_switch * pair_valid_mask.float()
            else:
                token_transport_error[:, 1:] = transport_error
                token_chart_switch[:, 1:] = chart_switch

        if valid_mask is None:
            clip_boundary_residual = weighted_residual.mean(dim=1)
            clip_boundary_overflow = weighted_overflow.mean(dim=1)
            clip_transport_error = token_transport_error[:, 1:].mean(dim=1) if clip_len >= 2 else token_transport_error.mean(dim=1)
            clip_chart_switch = token_chart_switch[:, 1:].mean(dim=1) if clip_len >= 2 else token_chart_switch.mean(dim=1)
            assignment_entropy = -(assignment_seq * assignment_seq.clamp(min=1e-8).log()).sum(dim=-1).mean(dim=1)
        else:
            weights = valid_mask.float()
            clip_boundary_residual = (weighted_residual * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
            clip_boundary_overflow = (weighted_overflow * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
            if pair_valid_mask is not None:
                pair_weights = pair_valid_mask.float()
                clip_transport_error = (token_transport_error[:, 1:] * pair_weights).sum(dim=1) / pair_weights.sum(dim=1).clamp(min=1.0)
                clip_chart_switch = (token_chart_switch[:, 1:] * pair_weights).sum(dim=1) / pair_weights.sum(dim=1).clamp(min=1.0)
            else:
                clip_transport_error = token_transport_error.mean(dim=1)
                clip_chart_switch = token_chart_switch.mean(dim=1)
            assignment_entropy = (
                -(assignment_seq * assignment_seq.clamp(min=1e-8).log()).sum(dim=-1) * weights
            ).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)

        chart_diversity = self._chart_diversity(centers, basis)
        return StableBoundaryOutput(
            assignment_logits=assignment_seq,
            assignment=assignment_seq,
            hard_assignment=F.one_hot(hard_assignment, num_classes=self.num_charts).float().reshape(batch_size, clip_len, self.num_charts),
            tangent_coordinates=coordinates_seq,
            projection=projection,
            token_boundary_residual=weighted_residual,
            clip_boundary_residual=clip_boundary_residual,
            token_boundary_overflow=weighted_overflow,
            clip_boundary_overflow=clip_boundary_overflow,
            token_transport_error=token_transport_error,
            clip_transport_error=clip_transport_error,
            token_chart_switch=token_chart_switch,
            clip_chart_switch=clip_chart_switch,
            assignment_entropy=assignment_entropy,
            chart_diversity=chart_diversity,
            pair_valid_mask=pair_valid_mask,
        )
