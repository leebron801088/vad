"""Normal prototype memory for one-class video anomaly detection."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(slots=True)
class PrototypeMemoryOutput:
    """Outputs produced by the normal prototype memory."""

    similarity: torch.Tensor
    assignment: torch.Tensor
    residual: torch.Tensor
    projection: torch.Tensor
    nearest_index: torch.Tensor
    diversity: torch.Tensor


class NormalPrototypeMemory(nn.Module):
    """Learnable normal prototype bank used for one-class compactness scoring."""

    def __init__(
        self,
        embed_dim: int,
        num_prototypes: int,
        topk: int,
        temperature: float,
        diversity_margin: float,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_prototypes = num_prototypes
        self.topk = topk
        self.temperature = temperature
        self.diversity_margin = diversity_margin
        self.prototypes = nn.Parameter(torch.randn(num_prototypes, embed_dim))
        self.register_buffer("_initialized_from_text", torch.tensor(False), persistent=False)
        nn.init.normal_(self.prototypes, std=0.02)

    def normalized_prototypes(self) -> torch.Tensor:
        """Return normalized prototype vectors."""

        return F.normalize(self.prototypes, dim=-1)

    def maybe_initialize_from_text(self, normal_text_features: torch.Tensor) -> None:
        """Initialize prototypes from normal prompt embeddings once when available."""

        if bool(self._initialized_from_text.item()) or normal_text_features.numel() == 0:
            return

        with torch.no_grad():
            source = F.normalize(normal_text_features, dim=-1)
            num_source = source.shape[0]
            indices = torch.linspace(
                0,
                max(num_source - 1, 0),
                steps=self.num_prototypes,
                device=source.device,
            ).round().long()
            selected = source.index_select(0, indices)
            self.prototypes.copy_(selected)
            self._initialized_from_text.fill_(True)

    def diversity_regularization(self) -> torch.Tensor:
        """Encourage prototypes to cover different normal modes."""

        prototypes = self.normalized_prototypes()
        similarity = prototypes @ prototypes.transpose(0, 1)
        eye = torch.eye(similarity.shape[0], device=similarity.device, dtype=torch.bool)
        off_diagonal = similarity.masked_fill(eye, 0.0)
        return torch.relu(off_diagonal.abs() - self.diversity_margin).mean()

    def forward(self, embeddings: torch.Tensor) -> PrototypeMemoryOutput:
        """Project embeddings onto the learnable normal prototype bank."""

        prototypes = self.normalized_prototypes()
        similarity = embeddings @ prototypes.transpose(0, 1)
        topk_values, topk_indices = similarity.topk(k=min(self.topk, prototypes.shape[0]), dim=-1)
        assignment = F.softmax(topk_values / self.temperature, dim=-1)
        chosen = prototypes[topk_indices]
        projection = (assignment.unsqueeze(-1) * chosen).sum(dim=1)
        projection = F.normalize(projection, dim=-1)
        residual = 1.0 - F.cosine_similarity(embeddings, projection, dim=-1)
        diversity = self.diversity_regularization()
        return PrototypeMemoryOutput(
            similarity=similarity,
            assignment=assignment,
            residual=residual,
            projection=projection,
            nearest_index=topk_indices[:, 0],
            diversity=diversity,
        )
