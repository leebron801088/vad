"""Frame-level score aggregation utilities."""

from __future__ import annotations

from typing import Any

import numpy as np


def accumulate_clip_scores(
    storage: dict[str, dict[str, Any]],
    video_id: str,
    start: int,
    end: int,
    score: float,
    num_frames: int,
    labels: np.ndarray | None = None,
) -> None:
    """Accumulate clip scores that will later be averaged per frame."""

    if video_id not in storage:
        storage[video_id] = {
            "scores": np.zeros(num_frames, dtype=np.float32),
            "counts": np.zeros(num_frames, dtype=np.float32),
            "labels": labels if labels is not None else None,
        }

    storage[video_id]["scores"][start:end] += float(score)
    storage[video_id]["counts"][start:end] += 1.0
    if labels is not None:
        storage[video_id]["labels"] = labels


def finalize_frame_scores(storage: dict[str, dict[str, Any]]) -> dict[str, dict[str, np.ndarray]]:
    """Average overlapping clip scores into frame-level scores."""

    result: dict[str, dict[str, np.ndarray]] = {}
    for video_id, item in storage.items():
        counts = np.maximum(item["counts"], 1.0)
        result[video_id] = {
            "scores": item["scores"] / counts,
            "labels": item["labels"] if item["labels"] is not None else np.zeros_like(item["scores"]),
        }
    return result


def smooth_frame_scores(scores: np.ndarray, window_size: int) -> np.ndarray:
    """Smooth frame scores with a centered moving average window."""

    if window_size <= 1 or scores.size == 0:
        return scores.astype(np.float32, copy=False)

    window_size = max(1, int(window_size))
    if window_size % 2 == 0:
        window_size += 1
    kernel = np.ones(window_size, dtype=np.float32) / float(window_size)
    return np.convolve(scores, kernel, mode="same").astype(np.float32)


def normalize_frame_scores(scores: np.ndarray) -> np.ndarray:
    """Min-max normalize per-video scores to reduce cross-scene scale bias."""

    if scores.size == 0:
        return scores.astype(np.float32, copy=False)

    min_value = float(scores.min())
    max_value = float(scores.max())
    if max_value - min_value < 1e-8:
        return np.zeros_like(scores, dtype=np.float32)
    normalized = (scores - min_value) / (max_value - min_value)
    return normalized.astype(np.float32)


def flatten_video_scores(video_scores: dict[str, dict[str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Flatten aggregated per-video predictions for global frame metrics."""

    label_list = []
    score_list = []
    for item in video_scores.values():
        label_list.append(item["labels"])
        score_list.append(item["scores"])
    if not label_list:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    return np.concatenate(label_list), np.concatenate(score_list)
