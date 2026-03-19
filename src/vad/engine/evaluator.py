"""Evaluation loop implementation."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional at runtime.
    def tqdm(iterable, **_kwargs):
        return iterable

from src.vad.engine.trainer import move_batch_to_device
from src.vad.utils import frame_level_auc, normalize_frame_scores, smooth_frame_scores


class Evaluator:
    """Frame-level evaluator for ShanghaiTech-style anomaly detection."""

    def __init__(self, model: torch.nn.Module, device: torch.device, logger) -> None:
        self.model = model
        self.device = device
        self.logger = logger

    def evaluate(self, loader, dry_run: bool = False) -> dict[str, float]:
        """Evaluate clip predictions and aggregate them into frame-level scores."""

        self.model.eval()
        max_batches = None
        if dry_run:
            max_batches = getattr(loader.dataset, "clips_per_video", None)
            max_batches = int(max_batches or 2) * 2

        storage: dict[str, dict[str, np.ndarray]] = {}
        clip_scores: list[float] = []
        clip_normality: list[float] = []
        clip_manifold: list[float] = []
        clip_boundary_residual: list[float] = []
        clip_boundary_overflow: list[float] = []
        clip_transport: list[float] = []
        clip_chart_switch: list[float] = []

        with torch.no_grad():
            for batch_index, batch in enumerate(tqdm(loader, desc="eval", leave=False)):
                if max_batches is not None and batch_index >= max_batches:
                    break

                batch = move_batch_to_device(batch, self.device)
                outputs = self.model(batch)
                frame_scores = outputs["frame_anomaly_score"].detach().cpu().numpy()
                frame_labels = batch["frame_labels"].detach().cpu().numpy()
                frame_indices = batch["frame_indices"].detach().cpu().numpy()
                valid_mask = batch["valid_mask"].detach().cpu().numpy()
                video_lengths = batch["video_num_frames"].detach().cpu().numpy()

                clip_scores.extend(outputs["clip_anomaly_score"].detach().cpu().tolist())
                clip_normality.extend(outputs["clip_normality_score"].detach().cpu().tolist())
                clip_manifold.extend(outputs["clip_manifold_residual"].detach().cpu().tolist())
                clip_boundary_residual.extend(outputs["clip_boundary_residual"].detach().cpu().tolist())
                clip_boundary_overflow.extend(outputs["clip_boundary_overflow"].detach().cpu().tolist())
                clip_transport.extend(outputs["clip_transport_error"].detach().cpu().tolist())
                clip_chart_switch.extend(outputs["clip_chart_switch"].detach().cpu().tolist())

                video_ids = batch["video_id"]
                for item_index, video_id in enumerate(video_ids):
                    num_frames = int(video_lengths[item_index])
                    if video_id not in storage:
                        storage[video_id] = {
                            "scores": np.zeros(num_frames, dtype=np.float32),
                            "counts": np.zeros(num_frames, dtype=np.float32),
                            "labels": np.zeros(num_frames, dtype=np.float32),
                        }

                    mask = valid_mask[item_index].astype(bool)
                    indices = frame_indices[item_index][mask]
                    storage[video_id]["scores"][indices] += frame_scores[item_index][mask]
                    storage[video_id]["counts"][indices] += 1.0
                    storage[video_id]["labels"][indices] = frame_labels[item_index][mask]

        eval_cfg = self.model.config.get("evaluation", {})
        smooth_window = int(eval_cfg.get("smooth_window", 1))
        normalize_per_video = bool(eval_cfg.get("normalize_per_video", False))

        all_scores: list[np.ndarray] = []
        all_labels: list[np.ndarray] = []
        for item in storage.values():
            counts = np.maximum(item["counts"], 1.0)
            scores = item["scores"] / counts
            if smooth_window > 1:
                scores = smooth_frame_scores(scores, smooth_window)
            if normalize_per_video:
                scores = normalize_frame_scores(scores)
            all_scores.append(scores)
            all_labels.append(item["labels"])

        if all_scores:
            labels = np.concatenate(all_labels)
            scores = np.concatenate(all_scores)
        else:
            labels = np.zeros(0, dtype=np.float32)
            scores = np.zeros(0, dtype=np.float32)

        mean_boundary_residual = float(np.mean(clip_boundary_residual)) if clip_boundary_residual else 0.0
        mean_transport = float(np.mean(clip_transport)) if clip_transport else 0.0
        metrics = {
            "frame_auc": frame_level_auc(labels, scores),
            "mean_clip_anomaly_score": float(np.mean(clip_scores)) if clip_scores else 0.0,
            "mean_clip_normality_score": float(np.mean(clip_normality)) if clip_normality else 0.0,
            "mean_clip_manifold_residual": float(np.mean(clip_manifold)) if clip_manifold else 0.0,
            "mean_clip_boundary_residual": mean_boundary_residual,
            "mean_clip_boundary_overflow": float(np.mean(clip_boundary_overflow)) if clip_boundary_overflow else 0.0,
            "mean_clip_transport_error": mean_transport,
            "mean_clip_chart_switch": float(np.mean(clip_chart_switch)) if clip_chart_switch else 0.0,
            "mean_clip_prototype_residual": mean_boundary_residual,
            "mean_clip_prediction_error": mean_transport,
        }
        return metrics
