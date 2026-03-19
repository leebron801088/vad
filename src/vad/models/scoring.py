"""Semantic scoring helpers."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def pairwise_cosine_similarity(video_embeddings: torch.Tensor, text_embeddings: torch.Tensor) -> torch.Tensor:
    """Compute cosine similarities between video and text embeddings."""

    if text_embeddings.numel() == 0:
        return torch.zeros(video_embeddings.shape[0], 0, device=video_embeddings.device, dtype=video_embeddings.dtype)
    video_embeddings = F.normalize(video_embeddings, dim=-1)
    text_embeddings = F.normalize(text_embeddings, dim=-1)
    return video_embeddings @ text_embeddings.transpose(0, 1)


def topk_assignment(similarity: torch.Tensor, k: int) -> torch.Tensor:
    """Create a hard Top-K semantic assignment."""

    if similarity.shape[-1] == 0:
        return similarity
    _, indices = similarity.topk(k=min(k, similarity.shape[-1]), dim=-1)
    assignment = torch.zeros_like(similarity)
    assignment.scatter_(dim=-1, index=indices, value=1.0)
    return assignment


def soft_topk_assignment(similarity: torch.Tensor, k: int, temperature: float) -> torch.Tensor:
    """Create a sparse soft Top-K semantic assignment distribution."""

    if similarity.shape[-1] == 0:
        return similarity
    values, indices = similarity.topk(k=min(k, similarity.shape[-1]), dim=-1)
    weights = F.softmax(values / temperature, dim=-1)
    assignment = torch.zeros_like(similarity)
    assignment.scatter_(dim=-1, index=indices, src=weights)
    return assignment


def normality_score(similarity: torch.Tensor, assignment: torch.Tensor) -> torch.Tensor:
    """Convert similarity and assignment into a `[0, 1]` normality score."""

    if similarity.shape[-1] == 0:
        return torch.zeros(similarity.shape[0], device=similarity.device, dtype=similarity.dtype)
    weights = assignment / assignment.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    weighted = (weights * similarity).sum(dim=-1)
    return ((weighted + 1.0) * 0.5).clamp(0.0, 1.0)


def abnormal_similarity_score(similarity: torch.Tensor, k: int = 1) -> torch.Tensor:
    """Convert abnormal prompt similarities into a positive anomaly component."""

    if similarity.shape[-1] == 0:
        return torch.zeros(similarity.shape[0], device=similarity.device, dtype=similarity.dtype)
    values, _ = similarity.topk(k=min(k, similarity.shape[-1]), dim=-1)
    return ((values.mean(dim=-1) + 1.0) * 0.5).clamp(0.0, 1.0)


def unified_anomaly_score(
    normality: torch.Tensor,
    abnormality: torch.Tensor,
    manifold_residual: torch.Tensor,
    evolution_score: torch.Tensor,
    alpha: float,
    beta: float,
    gamma: float,
    delta: float,
    prototype_residual: torch.Tensor | None = None,
    prediction_error: torch.Tensor | None = None,
    epsilon: float = 0.0,
    zeta: float = 0.0,
    boundary_residual: torch.Tensor | None = None,
    boundary_overflow: torch.Tensor | None = None,
    transport_error: torch.Tensor | None = None,
    chart_switch: torch.Tensor | None = None,
    eta: float = 0.0,
    theta: float = 0.0,
    iota: float = 0.0,
    kappa: float = 0.0,
) -> torch.Tensor:
    """Combine semantic, geometric, and temporal terms into a final anomaly score."""

    score = alpha * (1.0 - normality) + beta * abnormality + gamma * manifold_residual + delta * evolution_score
    if prototype_residual is not None:
        score = score + epsilon * prototype_residual
    if prediction_error is not None:
        score = score + zeta * prediction_error
    if boundary_residual is not None:
        score = score + eta * boundary_residual
    if boundary_overflow is not None:
        score = score + theta * boundary_overflow
    if transport_error is not None:
        score = score + iota * transport_error
    if chart_switch is not None:
        score = score + kappa * chart_switch
    return score


class SemanticScorer:
    """Unified scoring helper that supports Top-K and Soft Top-K assignment."""

    def __init__(self, topk: int, temperature: float, score_weights: dict[str, float]) -> None:
        self.topk = topk
        self.temperature = temperature
        self.score_weights = score_weights

    def build_normal_scores(self, similarity: torch.Tensor) -> dict[str, torch.Tensor]:
        """Build hard and soft semantic assignments plus normality scores."""

        hard_assignment = topk_assignment(similarity, self.topk)
        soft_assignment = soft_topk_assignment(similarity, self.topk, self.temperature)
        return {
            "hard_assignment": hard_assignment,
            "soft_assignment": soft_assignment,
            "normality_score": normality_score(similarity, soft_assignment),
        }
