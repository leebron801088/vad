"""Frame and feature loading helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def build_clip_indices(
    num_frames: int,
    start: int,
    clip_len: int,
    sampling_rate: int,
) -> tuple[list[int], list[bool]]:
    """Build clip indices with edge padding and a validity mask."""

    indices: list[int] = []
    valid: list[bool] = []
    if num_frames <= 0:
        return [0] * clip_len, [False] * clip_len

    for offset in range(clip_len):
        index = start + offset * sampling_rate
        is_valid = index < num_frames
        indices.append(min(index, num_frames - 1))
        valid.append(is_valid)
    return indices, valid


def load_feature_tensor(path: str | Path) -> torch.Tensor:
    """Load a feature tensor from `.npy` or `.pt`."""

    suffix = Path(path).suffix.lower()
    if suffix == ".npy":
        array = np.load(path)
        return torch.from_numpy(array).float()
    if suffix in {".pt", ".pth"}:
        tensor = torch.load(path, map_location="cpu")
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Expected tensor in {path}, but found {type(tensor)!r}")
        return tensor.float()
    raise ValueError(f"Unsupported feature file format: {path}")


def load_feature_clip(
    path: str | Path,
    start: int,
    clip_len: int,
    sampling_rate: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load a fixed-length feature clip and return indices and a valid mask."""

    features = load_feature_tensor(path)
    if features.ndim != 2:
        raise ValueError("Expected feature tensor with shape [num_frames, dim].")

    indices, valid = build_clip_indices(features.shape[0], start, clip_len, sampling_rate)
    clip = features[indices]
    return clip, torch.tensor(indices, dtype=torch.long), torch.tensor(valid, dtype=torch.bool)


def _sorted_frame_paths(frame_dir: str | Path) -> list[Path]:
    return sorted([path for path in Path(frame_dir).iterdir() if path.is_file()])


def load_frame_clip(
    frame_dir: str | Path,
    start: int,
    clip_len: int,
    sampling_rate: int,
    transform,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load raw frames from a directory into a fixed-length tensor clip."""

    from PIL import Image

    frame_paths = _sorted_frame_paths(frame_dir)
    indices, valid = build_clip_indices(len(frame_paths), start, clip_len, sampling_rate)
    frames = []
    for index in indices:
        image = Image.open(frame_paths[index]).convert("RGB")
        frames.append(transform(image))
    clip = torch.stack(frames, dim=0)
    return clip, torch.tensor(indices, dtype=torch.long), torch.tensor(valid, dtype=torch.bool)
