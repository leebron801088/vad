"""Loss factory and total loss assembly."""

from __future__ import annotations

from typing import Any

from src.vad.registry import Registry

from .abnormal_repulsion import AbnormalTextRepulsionLoss
from .contrastive import MultiPositiveInfoNCELoss
from .manifold_loss import ManifoldRegularizationLoss
from .soft_topk import SoftTopKLoss
from .temporal_consistency import TemporalConsistencyLoss

LOSS_REGISTRY = Registry("losses")


@LOSS_REGISTRY.register("contrastive")
def build_contrastive(config: dict[str, Any]) -> MultiPositiveInfoNCELoss:
    return MultiPositiveInfoNCELoss(temperature=float(config["temperature"]))


@LOSS_REGISTRY.register("soft_topk")
def build_soft_topk(config: dict[str, Any]) -> SoftTopKLoss:
    return SoftTopKLoss(temperature=float(config["temperature"]))


@LOSS_REGISTRY.register("abnormal_repulsion")
def build_abnormal_repulsion(config: dict[str, Any]) -> AbnormalTextRepulsionLoss:
    return AbnormalTextRepulsionLoss(margin=float(config["margin"]))


@LOSS_REGISTRY.register("manifold")
def build_manifold(config: dict[str, Any]) -> ManifoldRegularizationLoss:
    return ManifoldRegularizationLoss(laplacian_weight=float(config["laplacian_weight"]))


@LOSS_REGISTRY.register("temporal_consistency")
def build_temporal_consistency(config: dict[str, Any]) -> TemporalConsistencyLoss:
    return TemporalConsistencyLoss(branch_alignment_weight=float(config["branch_alignment_weight"]))


def build_losses(config: dict[str, Any]) -> dict[str, Any]:
    """Instantiate enabled loss functions from config."""

    built: dict[str, Any] = {}
    for name, loss_cfg in config["losses"].items():
        if bool(loss_cfg.get("enabled", False)):
            built[name] = LOSS_REGISTRY.build(name, loss_cfg)
    return built


def compute_total_loss(
    outputs: dict[str, Any],
    batch: dict[str, Any],
    losses: dict[str, Any],
    config: dict[str, Any],
) -> tuple[Any, dict[str, float]]:
    """Compute the weighted sum of enabled losses."""

    metrics: dict[str, float] = {}
    total_loss = outputs["clip_anomaly_score"].new_tensor(0.0)
    loss_cfg = config["losses"]

    if "contrastive" in losses:
        contrastive = losses["contrastive"](
            outputs["pooled_normal_similarity"],
            outputs["clip_soft_assignment"],
        )
        total_loss = total_loss + float(loss_cfg["contrastive"]["weight"]) * contrastive
        metrics["loss_contrastive"] = float(contrastive.detach())

    if "soft_topk" in losses:
        soft_topk = losses["soft_topk"](
            outputs["token_normal_similarity"].reshape(-1, outputs["token_normal_similarity"].shape[-1]),
            outputs["soft_assignment"].reshape(-1, outputs["soft_assignment"].shape[-1]),
        )
        total_loss = total_loss + float(loss_cfg["soft_topk"]["weight"]) * soft_topk
        metrics["loss_soft_topk"] = float(soft_topk.detach())

    if "abnormal_repulsion" in losses:
        abnormal_repulsion = losses["abnormal_repulsion"](outputs["pooled_abnormal_similarity"])
        total_loss = total_loss + float(loss_cfg["abnormal_repulsion"]["weight"]) * abnormal_repulsion
        metrics["loss_abnormal_repulsion"] = float(abnormal_repulsion.detach())

    if "manifold" in losses:
        manifold = losses["manifold"](outputs["clip_manifold_residual"], outputs["laplacian_penalty"].unsqueeze(0))
        total_loss = total_loss + float(loss_cfg["manifold"]["weight"]) * manifold
        metrics["loss_manifold"] = float(manifold.detach())

    if "temporal_consistency" in losses:
        temporal = losses["temporal_consistency"](
            outputs["token_features"],
            outputs["state_tokens"],
            outputs["delta_tokens"],
            batch.get("valid_mask"),
        )
        total_loss = total_loss + float(loss_cfg["temporal_consistency"]["weight"]) * temporal
        metrics["loss_temporal_consistency"] = float(temporal.detach())

    metrics["loss_total"] = float(total_loss.detach())
    return total_loss, metrics
