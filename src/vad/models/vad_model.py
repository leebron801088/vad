"""Main normal-only video anomaly model."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .clip_backbone import build_clip_wrappers
from .event_evolution import EventEvolutionEncoder
from .manifold import SemanticManifoldRegularizer
from .scoring import (
    SemanticScorer,
    abnormal_similarity_score,
    pairwise_cosine_similarity,
    unified_anomaly_score,
)
from .stable_boundary import StableTangentBoundary
from .temporal_transformer import TemporalTransformerEncoder


class VideoAnomalyModel(nn.Module):
    """Normal-only video anomaly detector with stable tangent-boundary modeling."""

    def __init__(
        self,
        config: dict[str, Any],
        normal_prompts: list[str],
        abnormal_prompts: list[str],
    ) -> None:
        super().__init__()
        self.config = config
        self.normal_prompts = normal_prompts
        self.abnormal_prompts = abnormal_prompts

        self.visual_encoder, self.text_encoder, embed_dim = build_clip_wrappers(config)
        feature_dim = int(config["dataset"]["feature_dim"])
        self.feature_adapter = nn.Identity() if feature_dim == embed_dim else nn.Linear(feature_dim, embed_dim)

        adapter_cfg = config["model"].get("adapter", {})
        adapter_hidden_dim = int(adapter_cfg.get("hidden_dim", embed_dim * 2))
        adapter_dropout = float(adapter_cfg.get("dropout", 0.1))
        self.video_adapter = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, adapter_hidden_dim),
            nn.GELU(),
            nn.Dropout(adapter_dropout),
            nn.Linear(adapter_hidden_dim, embed_dim),
        )

        temporal_cfg = config["model"]["temporal"]
        temporal_type = temporal_cfg.get("type", "event_evolution")
        if temporal_type == "transformer":
            self.temporal_encoder: nn.Module = TemporalTransformerEncoder(
                embed_dim=embed_dim,
                num_layers=int(temporal_cfg["num_layers"]),
                num_heads=int(temporal_cfg["num_heads"]),
                dropout=float(temporal_cfg["dropout"]),
                max_len=int(temporal_cfg["max_len"]),
            )
        elif temporal_type == "event_evolution":
            self.temporal_encoder = EventEvolutionEncoder(
                embed_dim=embed_dim,
                num_layers=int(temporal_cfg["num_layers"]),
                num_heads=int(temporal_cfg["num_heads"]),
                dropout=float(temporal_cfg["dropout"]),
                max_len=int(temporal_cfg["max_len"]),
            )
        else:
            raise ValueError(f"Unsupported temporal encoder type: {temporal_type}")

        manifold_cfg = config["model"]["manifold"]
        self.manifold = SemanticManifoldRegularizer(
            method=manifold_cfg.get("method", "weighted_anchor_reconstruction"),
            k=int(manifold_cfg["k"]),
            temperature=float(manifold_cfg["temperature"]),
        )

        boundary_cfg = config["model"].get("boundary", {})
        tangent_dim = min(int(boundary_cfg.get("tangent_dim", max(4, embed_dim // 4))), embed_dim)
        self.stable_boundary = StableTangentBoundary(
            embed_dim=embed_dim,
            num_charts=int(boundary_cfg.get("num_charts", 16)),
            tangent_dim=tangent_dim,
            assignment_temperature=float(boundary_cfg.get("assignment_temperature", 0.15)),
            radius_init=float(boundary_cfg.get("radius_init", 1.0)),
            chart_momentum=float(boundary_cfg.get("chart_momentum", 0.95)),
            diversity_margin=float(boundary_cfg.get("diversity_margin", 0.15)),
        )

        score_cfg = config["model"]["scoring"]
        self.scorer = SemanticScorer(
            topk=int(score_cfg["topk"]),
            temperature=float(score_cfg["soft_topk_temperature"]),
            score_weights=score_cfg,
        )

        self.register_buffer("_normal_text_features", torch.zeros(0, embed_dim), persistent=False)
        self.register_buffer("_abnormal_text_features", torch.zeros(0, embed_dim), persistent=False)

    @property
    def device(self) -> torch.device:
        """Return the current model device."""

        return next(self.parameters()).device

    def cache_text_features(self, force: bool = False) -> None:
        """Encode and cache prompt features on the current device."""

        cache_enabled = bool(self.config["text"].get("cache_features", True))
        if cache_enabled and self._normal_text_features.numel() > 0 and not force:
            return

        if cache_enabled:
            with torch.no_grad():
                normal = self.text_encoder.encode_prompts(self.normal_prompts, device=self.device)
                abnormal = self.text_encoder.encode_prompts(self.abnormal_prompts, device=self.device)
        else:
            with torch.set_grad_enabled(self.training and any(p.requires_grad for p in self.text_encoder.parameters())):
                normal = self.text_encoder.encode_prompts(self.normal_prompts, device=self.device)
                abnormal = self.text_encoder.encode_prompts(self.abnormal_prompts, device=self.device)

        self._normal_text_features = F.normalize(normal, dim=-1) if normal.numel() > 0 else normal
        self._abnormal_text_features = F.normalize(abnormal, dim=-1) if abnormal.numel() > 0 else abnormal

    def encode_video(self, clip: torch.Tensor, input_type: str) -> torch.Tensor:
        """Encode either raw frames or pre-extracted features into adapted embeddings."""

        if input_type == "frames":
            encoded = self.visual_encoder(clip)
        else:
            encoded = self.feature_adapter(clip)
        adapted = encoded + self.video_adapter(encoded)
        return F.normalize(adapted, dim=-1)

    def _normalize_input_type(self, input_type: Any) -> str:
        if isinstance(input_type, str):
            return input_type
        if isinstance(input_type, (list, tuple)) and input_type:
            return str(input_type[0])
        raise TypeError(f"Unsupported input_type value: {input_type!r}")

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Run a forward pass and return features, scores, and auxiliary outputs."""

        self.cache_text_features()

        clip = batch["clip"]
        valid_mask = batch.get("valid_mask")
        input_type = self._normalize_input_type(batch["input_type"])

        encoded_frames = self.encode_video(clip, input_type=input_type)
        temporal_outputs = self.temporal_encoder(encoded_frames, valid_mask=valid_mask)
        token_features = F.normalize(temporal_outputs["token_features"], dim=-1)
        pooled_video = F.normalize(temporal_outputs["pooled"], dim=-1)

        batch_size, clip_len, embed_dim = token_features.shape
        flat_tokens = token_features.reshape(batch_size * clip_len, embed_dim)

        token_normal_similarity = pairwise_cosine_similarity(flat_tokens, self._normal_text_features)
        token_abnormal_similarity = pairwise_cosine_similarity(flat_tokens, self._abnormal_text_features)
        pooled_normal_similarity = pairwise_cosine_similarity(pooled_video, self._normal_text_features)
        pooled_abnormal_similarity = pairwise_cosine_similarity(pooled_video, self._abnormal_text_features)

        token_scores = self.scorer.build_normal_scores(token_normal_similarity)
        clip_scores = self.scorer.build_normal_scores(pooled_normal_similarity)

        token_manifold = self.manifold(flat_tokens, self._normal_text_features)
        pooled_manifold = self.manifold(pooled_video, self._normal_text_features)
        boundary_outputs = self.stable_boundary(token_features, valid_mask=valid_mask)

        token_abnormality = abnormal_similarity_score(token_abnormal_similarity, k=1).reshape(batch_size, clip_len)
        clip_abnormality = abnormal_similarity_score(pooled_abnormal_similarity, k=1)
        token_normality = token_scores["normality_score"].reshape(batch_size, clip_len)
        clip_normality = clip_scores["normality_score"]
        token_manifold_residual = token_manifold.residual.reshape(batch_size, clip_len)
        clip_manifold_residual = pooled_manifold.residual
        token_evolution_score = temporal_outputs["token_evolution_score"]
        clip_evolution_score = temporal_outputs["evolution_score"]

        score_cfg = self.config["model"]["scoring"]
        token_anomaly_score = unified_anomaly_score(
            normality=token_normality,
            abnormality=token_abnormality,
            manifold_residual=token_manifold_residual,
            evolution_score=token_evolution_score,
            alpha=float(score_cfg.get("alpha", 0.0)),
            beta=float(score_cfg.get("beta", 0.0)),
            gamma=float(score_cfg.get("gamma", 0.0)),
            delta=float(score_cfg.get("delta", 0.0)),
            boundary_residual=boundary_outputs.token_boundary_residual,
            boundary_overflow=boundary_outputs.token_boundary_overflow,
            transport_error=boundary_outputs.token_transport_error,
            chart_switch=boundary_outputs.token_chart_switch,
            eta=float(score_cfg.get("eta", 0.0)),
            theta=float(score_cfg.get("theta", 0.0)),
            iota=float(score_cfg.get("iota", 0.0)),
            kappa=float(score_cfg.get("kappa", 0.0)),
        )

        if valid_mask is None:
            token_clip_anomaly = token_anomaly_score.mean(dim=1)
        else:
            weights = valid_mask.float()
            token_clip_anomaly = (token_anomaly_score * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)

        clip_boundary_score = unified_anomaly_score(
            normality=clip_normality,
            abnormality=clip_abnormality,
            manifold_residual=clip_manifold_residual,
            evolution_score=clip_evolution_score,
            alpha=float(score_cfg.get("alpha", 0.0)),
            beta=float(score_cfg.get("beta", 0.0)),
            gamma=float(score_cfg.get("gamma", 0.0)),
            delta=float(score_cfg.get("delta", 0.0)),
            boundary_residual=boundary_outputs.clip_boundary_residual,
            boundary_overflow=boundary_outputs.clip_boundary_overflow,
            transport_error=boundary_outputs.clip_transport_error,
            chart_switch=boundary_outputs.clip_chart_switch,
            eta=float(score_cfg.get("eta", 0.0)),
            theta=float(score_cfg.get("theta", 0.0)),
            iota=float(score_cfg.get("iota", 0.0)),
            kappa=float(score_cfg.get("kappa", 0.0)),
        )
        clip_anomaly_score = 0.5 * token_clip_anomaly + 0.5 * clip_boundary_score

        return {
            "encoded_frames": encoded_frames,
            "token_features": token_features,
            "pooled_video": pooled_video,
            "token_normal_similarity": token_normal_similarity.reshape(batch_size, clip_len, -1),
            "pooled_normal_similarity": pooled_normal_similarity,
            "token_abnormal_similarity": token_abnormal_similarity.reshape(batch_size, clip_len, -1),
            "pooled_abnormal_similarity": pooled_abnormal_similarity,
            "hard_assignment": token_scores["hard_assignment"].reshape(batch_size, clip_len, -1),
            "soft_assignment": token_scores["soft_assignment"].reshape(batch_size, clip_len, -1),
            "clip_soft_assignment": clip_scores["soft_assignment"],
            "boundary_assignment": boundary_outputs.assignment,
            "boundary_hard_assignment": boundary_outputs.hard_assignment,
            "tangent_coordinates": boundary_outputs.tangent_coordinates,
            "boundary_projection": boundary_outputs.projection,
            "token_normality_score": token_normality,
            "clip_normality_score": clip_normality,
            "token_abnormality_score": token_abnormality,
            "clip_abnormality_score": clip_abnormality,
            "token_manifold_residual": token_manifold_residual,
            "clip_manifold_residual": clip_manifold_residual,
            "laplacian_penalty": pooled_manifold.laplacian_penalty.mean(),
            "token_evolution_score": token_evolution_score,
            "clip_evolution_score": clip_evolution_score,
            "token_boundary_residual": boundary_outputs.token_boundary_residual,
            "clip_boundary_residual": boundary_outputs.clip_boundary_residual,
            "token_boundary_overflow": boundary_outputs.token_boundary_overflow,
            "clip_boundary_overflow": boundary_outputs.clip_boundary_overflow,
            "token_transport_error": boundary_outputs.token_transport_error,
            "clip_transport_error": boundary_outputs.clip_transport_error,
            "token_chart_switch": boundary_outputs.token_chart_switch,
            "clip_chart_switch": boundary_outputs.clip_chart_switch,
            "assignment_entropy": boundary_outputs.assignment_entropy,
            "chart_diversity": boundary_outputs.chart_diversity,
            "boundary_pair_valid_mask": boundary_outputs.pair_valid_mask,
            "token_prototype_residual": boundary_outputs.token_boundary_residual,
            "clip_prototype_residual": boundary_outputs.clip_boundary_residual,
            "prototype_diversity": boundary_outputs.chart_diversity,
            "token_prediction_error": boundary_outputs.token_transport_error,
            "clip_prediction_error": boundary_outputs.clip_transport_error,
            "prediction_pair_valid_mask": boundary_outputs.pair_valid_mask,
            "predicted_tokens": boundary_outputs.projection,
            "frame_anomaly_score": token_anomaly_score,
            "clip_anomaly_score": clip_anomaly_score,
            "state_tokens": temporal_outputs["state_tokens"],
            "delta_tokens": temporal_outputs["delta_tokens"],
        }


def build_model(
    config: dict[str, Any],
    normal_prompts: list[str],
    abnormal_prompts: list[str],
) -> VideoAnomalyModel:
    """Factory for the main VAD model."""

    return VideoAnomalyModel(
        config=config,
        normal_prompts=normal_prompts,
        abnormal_prompts=abnormal_prompts,
    )
