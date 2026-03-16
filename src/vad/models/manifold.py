"""Semantic manifold approximation utilities."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(slots=True)
class SemanticManifoldOutput:
    """Projection outputs for the normal semantic manifold approximation."""

    projection: torch.Tensor
    residual: torch.Tensor
    weights: torch.Tensor
    indices: torch.Tensor
    laplacian_penalty: torch.Tensor


class SemanticManifoldRegularizer(nn.Module):
    """Approximate a normal semantic manifold with local anchor reconstruction."""

    def __init__(
        self,
        method: str = "weighted_anchor_reconstruction",
        k: int = 3,
        temperature: float = 0.07,
    ) -> None:
        super().__init__()
        self.method = method
        self.k = k
        self.temperature = temperature

    def build_knn_graph(self, anchor_features: torch.Tensor) -> torch.Tensor:
        """Build a text-anchor kNN graph used by the manifold approximation."""

        if anchor_features.shape[0] <= 1:
            return torch.zeros(anchor_features.shape[0], 0, dtype=torch.long, device=anchor_features.device)
        similarity = anchor_features @ anchor_features.transpose(0, 1)
        _, indices = similarity.topk(k=min(self.k + 1, anchor_features.shape[0]), dim=-1)
        return indices[:, 1:]

    def _weighted_anchor_projection(
        self,
        video_embeddings: torch.Tensor,
        anchor_features: torch.Tensor,
    ) -> SemanticManifoldOutput:
        similarity = video_embeddings @ anchor_features.transpose(0, 1)
        topk_values, topk_indices = similarity.topk(k=min(self.k, anchor_features.shape[0]), dim=-1)
        weights = F.softmax(topk_values / self.temperature, dim=-1)
        anchors = anchor_features[topk_indices]
        projection = (weights.unsqueeze(-1) * anchors).sum(dim=1)
        projection = F.normalize(projection, dim=-1)
        residual = 1.0 - F.cosine_similarity(video_embeddings, projection, dim=-1)

        graph = self.build_knn_graph(anchor_features)
        if graph.shape[1] == 0:
            laplacian_penalty = residual.new_tensor(0.0)
        else:
            neighbor_embeddings = anchor_features[graph]
            neighbor_center = neighbor_embeddings.mean(dim=1)
            laplacian_penalty = (anchor_features - neighbor_center).pow(2).mean()
        return SemanticManifoldOutput(
            projection=projection,
            residual=residual,
            weights=weights,
            indices=topk_indices,
            laplacian_penalty=laplacian_penalty.expand_as(residual),
        )

    def forward(self, video_embeddings: torch.Tensor, anchor_features: torch.Tensor) -> SemanticManifoldOutput:
        """Project video embeddings into the normal text manifold approximation."""

        if anchor_features.numel() == 0:
            zeros = torch.zeros(video_embeddings.shape[0], device=video_embeddings.device, dtype=video_embeddings.dtype)
            empty_indices = torch.zeros(video_embeddings.shape[0], 0, dtype=torch.long, device=video_embeddings.device)
            empty_weights = torch.zeros(video_embeddings.shape[0], 0, device=video_embeddings.device)
            return SemanticManifoldOutput(
                projection=video_embeddings,
                residual=zeros,
                weights=empty_weights,
                indices=empty_indices,
                laplacian_penalty=zeros,
            )

        if self.method in {"weighted_anchor_reconstruction", "knn_manifold_projection", "laplacian_regularization"}:
            return self._weighted_anchor_projection(video_embeddings, anchor_features)
        raise ValueError(f"Unsupported manifold method: {self.method}")
