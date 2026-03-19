"""Loss factory and total loss assembly."""

from __future__ import annotations

from typing import Any

from src.vad.registry import Registry

from .abnormal_repulsion import AbnormalTextRepulsionLoss
from .boundary import BoundaryTransportLoss, StableBoundaryLoss
from .contrastive import MultiPositiveInfoNCELoss
from .manifold_loss import ManifoldRegularizationLoss
from .normality import AnomalySuppressionLoss, NormalityMaximizationLoss, SemanticSeparationLoss
from .prediction import TemporalPredictionLoss
from .prototype import PrototypeCompactnessLoss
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


@LOSS_REGISTRY.register("normality")
def build_normality(config: dict[str, Any]) -> NormalityMaximizationLoss:
    return NormalityMaximizationLoss(token_weight=float(config.get("token_weight", 0.5)))


@LOSS_REGISTRY.register("separation")
def build_separation(config: dict[str, Any]) -> SemanticSeparationLoss:
    return SemanticSeparationLoss(
        margin=float(config.get("margin", 0.2)),
        token_weight=float(config.get("token_weight", 0.5)),
    )


@LOSS_REGISTRY.register("anomaly_suppression")
def build_anomaly_suppression(config: dict[str, Any]) -> AnomalySuppressionLoss:
    return AnomalySuppressionLoss(token_weight=float(config.get("token_weight", 0.5)))


@LOSS_REGISTRY.register("boundary")
def build_boundary(config: dict[str, Any]) -> StableBoundaryLoss:
    return StableBoundaryLoss(
        token_weight=float(config.get("token_weight", 0.5)),
        overflow_weight=float(config.get("overflow_weight", 1.0)),
        diversity_weight=float(config.get("diversity_weight", 0.1)),
        entropy_weight=float(config.get("entropy_weight", 0.02)),
    )


@LOSS_REGISTRY.register("transport")
def build_transport(config: dict[str, Any]) -> BoundaryTransportLoss:
    return BoundaryTransportLoss(
        token_weight=float(config.get("token_weight", 0.5)),
        switch_weight=float(config.get("switch_weight", 0.25)),
    )


@LOSS_REGISTRY.register("prototype")
def build_prototype(config: dict[str, Any]) -> PrototypeCompactnessLoss:
    return PrototypeCompactnessLoss(
        token_weight=float(config.get("token_weight", 0.5)),
        diversity_weight=float(config.get("diversity_weight", 0.1)),
    )


@LOSS_REGISTRY.register("prediction")
def build_prediction(config: dict[str, Any]) -> TemporalPredictionLoss:
    return TemporalPredictionLoss(token_weight=float(config.get("token_weight", 0.5)))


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

    if "normality" in losses:
        normality = losses["normality"](
            outputs["clip_normality_score"],
            outputs["token_normality_score"],
            batch.get("valid_mask"),
        )
        total_loss = total_loss + float(loss_cfg["normality"]["weight"]) * normality
        metrics["loss_normality"] = float(normality.detach())

    if "separation" in losses:
        separation = losses["separation"](
            outputs["clip_normality_score"],
            outputs["clip_abnormality_score"],
            outputs["token_normality_score"],
            outputs["token_abnormality_score"],
            batch.get("valid_mask"),
        )
        total_loss = total_loss + float(loss_cfg["separation"]["weight"]) * separation
        metrics["loss_separation"] = float(separation.detach())

    if "boundary" in losses:
        boundary = losses["boundary"](
            outputs["clip_boundary_residual"],
            outputs["token_boundary_residual"],
            outputs["clip_boundary_overflow"],
            outputs["token_boundary_overflow"],
            outputs["assignment_entropy"],
            outputs["chart_diversity"],
            batch.get("valid_mask"),
        )
        total_loss = total_loss + float(loss_cfg["boundary"]["weight"]) * boundary
        metrics["loss_boundary"] = float(boundary.detach())

    if "transport" in losses:
        transport = losses["transport"](
            outputs["clip_transport_error"],
            outputs["token_transport_error"],
            outputs["clip_chart_switch"],
            outputs["token_chart_switch"],
            outputs.get("boundary_pair_valid_mask"),
        )
        total_loss = total_loss + float(loss_cfg["transport"]["weight"]) * transport
        metrics["loss_transport"] = float(transport.detach())

    if "prototype" in losses:
        prototype = losses["prototype"](
            outputs["clip_prototype_residual"],
            outputs["token_prototype_residual"],
            outputs["prototype_diversity"],
            batch.get("valid_mask"),
        )
        total_loss = total_loss + float(loss_cfg["prototype"]["weight"]) * prototype
        metrics["loss_prototype"] = float(prototype.detach())

    if "prediction" in losses:
        prediction = losses["prediction"](
            outputs["clip_prediction_error"],
            outputs["token_prediction_error"],
            outputs.get("prediction_pair_valid_mask"),
        )
        total_loss = total_loss + float(loss_cfg["prediction"]["weight"]) * prediction
        metrics["loss_prediction"] = float(prediction.detach())

    if "anomaly_suppression" in losses:
        anomaly_suppression = losses["anomaly_suppression"](
            outputs["clip_anomaly_score"],
            outputs["frame_anomaly_score"],
            batch.get("valid_mask"),
        )
        total_loss = total_loss + float(loss_cfg["anomaly_suppression"]["weight"]) * anomaly_suppression
        metrics["loss_anomaly_suppression"] = float(anomaly_suppression.detach())

    if "abnormal_repulsion" in losses:
        pooled_repulsion = losses["abnormal_repulsion"](outputs["pooled_abnormal_similarity"])
        token_repulsion = losses["abnormal_repulsion"](
            outputs["token_abnormal_similarity"].reshape(-1, outputs["token_abnormal_similarity"].shape[-1])
        )
        abnormal_repulsion = 0.5 * (pooled_repulsion + token_repulsion)
        total_loss = total_loss + float(loss_cfg["abnormal_repulsion"]["weight"]) * abnormal_repulsion
        metrics["loss_abnormal_repulsion"] = float(abnormal_repulsion.detach())

    if "manifold" in losses:
        pooled_manifold = losses["manifold"](outputs["clip_manifold_residual"], outputs["laplacian_penalty"].unsqueeze(0))
        token_manifold = losses["manifold"](outputs["token_manifold_residual"].reshape(-1), None)
        manifold = 0.5 * (pooled_manifold + token_manifold)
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
