"""ShanghaiTech dataset and dry-run synthetic datasets."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .prompt_loader import PromptSet, load_prompt_file
from .transforms import build_frame_transform
from .video_loader import load_feature_clip, load_feature_tensor, load_frame_clip


@dataclass(slots=True)
class VideoRecord:
    """Manifest entry describing one ShanghaiTech video sample."""

    video_id: str
    subset: str
    input_type: str
    source: str
    num_frames: int
    is_normal: bool
    label_path: str | None = None


def _load_manifest(path: str | Path) -> list[VideoRecord]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise TypeError("Split manifest must be a JSON list.")

    records: list[VideoRecord] = []
    for item in payload:
        if not isinstance(item, dict):
            raise TypeError("Each manifest item must be a mapping.")
        source = item.get("feature_path") or item.get("frame_dir")
        input_type = item.get("input_type") or ("features" if item.get("feature_path") else "frames")
        if source is None:
            raise ValueError("Each manifest entry must define feature_path or frame_dir.")
        records.append(
            VideoRecord(
                video_id=str(item["video_id"]),
                subset=str(item.get("subset", "unknown")),
                input_type=str(input_type),
                source=str(source),
                num_frames=int(item["num_frames"]),
                is_normal=bool(item.get("is_normal", True)),
                label_path=item.get("label_path"),
            )
        )
    return records


def _build_clip_starts(num_frames: int, clip_len: int, stride: int, sampling_rate: int) -> list[int]:
    effective_span = 1 + (clip_len - 1) * sampling_rate
    if num_frames <= effective_span:
        return [0]
    starts = list(range(0, num_frames - effective_span + 1, stride))
    if starts[-1] != num_frames - effective_span:
        starts.append(num_frames - effective_span)
    return starts


class ShanghaiTechDataset(Dataset[dict[str, Any]]):
    """Dataset for ShanghaiTech raw frames or pre-extracted features."""

    def __init__(
        self,
        split_file: str | Path,
        mode: str,
        clip_len: int,
        stride: int,
        sampling_rate: int,
        frame_transform=None,
        max_clips_per_video: int | None = None,
    ) -> None:
        self.records = _load_manifest(split_file)
        self.mode = mode
        self.clip_len = clip_len
        self.stride = stride
        self.sampling_rate = sampling_rate
        self.frame_transform = frame_transform
        self.max_clips_per_video = max_clips_per_video
        self._label_cache: dict[str, np.ndarray] = {}
        self.samples = self._build_samples()

    def _build_samples(self) -> list[dict[str, Any]]:
        samples: list[dict[str, Any]] = []
        for record in self.records:
            if self.mode == "train" and not record.is_normal:
                continue
            starts = _build_clip_starts(
                num_frames=record.num_frames,
                clip_len=self.clip_len,
                stride=self.stride,
                sampling_rate=self.sampling_rate,
            )
            if self.max_clips_per_video is not None:
                starts = starts[: self.max_clips_per_video]
            for start in starts:
                end = min(record.num_frames, start + self.clip_len * self.sampling_rate)
                samples.append({"record": record, "start": start, "end": end})
        if self.mode == "train" and not samples:
            raise RuntimeError("Training split contains no normal clips.")
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def _load_labels(self, record: VideoRecord) -> np.ndarray:
        if record.label_path is None:
            return np.zeros(record.num_frames, dtype=np.float32)
        if record.video_id not in self._label_cache:
            suffix = Path(record.label_path).suffix.lower()
            if suffix == ".npy":
                labels = np.load(record.label_path).astype(np.float32)
            else:
                labels = np.loadtxt(record.label_path, dtype=np.float32)
            if labels.shape[0] < record.num_frames:
                pad = np.zeros(record.num_frames - labels.shape[0], dtype=np.float32)
                labels = np.concatenate([labels, pad], axis=0)
            self._label_cache[record.video_id] = labels[: record.num_frames]
        return self._label_cache[record.video_id]

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        record: VideoRecord = sample["record"]
        if record.input_type == "features":
            clip, indices, valid_mask = load_feature_clip(
                path=record.source,
                start=sample["start"],
                clip_len=self.clip_len,
                sampling_rate=self.sampling_rate,
            )
        else:
            if self.frame_transform is None:
                raise ValueError("frame_transform is required for raw-frame loading.")
            clip, indices, valid_mask = load_frame_clip(
                frame_dir=record.source,
                start=sample["start"],
                clip_len=self.clip_len,
                sampling_rate=self.sampling_rate,
                transform=self.frame_transform,
            )

        labels = self._load_labels(record)
        clip_labels = labels[indices.numpy()].astype(np.float32)
        return {
            "video_id": record.video_id,
            "clip": clip,
            "input_type": record.input_type,
            "start": int(sample["start"]),
            "end": int(sample["end"]),
            "frame_indices": indices,
            "valid_mask": valid_mask,
            "frame_labels": torch.from_numpy(clip_labels),
            "video_num_frames": int(record.num_frames),
            "is_normal": torch.tensor(float(record.is_normal), dtype=torch.float32),
        }


class SyntheticShanghaiTechDataset(Dataset[dict[str, Any]]):
    """Small in-memory dataset used by smoke tests and CLI dry-runs."""

    def __init__(
        self,
        split: str,
        clip_len: int,
        feature_dim: int,
        num_videos: int,
        clips_per_video: int,
    ) -> None:
        self.split = split
        self.clip_len = clip_len
        self.feature_dim = feature_dim
        self.num_videos = num_videos
        self.clips_per_video = clips_per_video
        self.video_num_frames = clip_len * clips_per_video

    def __len__(self) -> int:
        return self.num_videos * self.clips_per_video

    def __getitem__(self, index: int) -> dict[str, Any]:
        video_index = index // self.clips_per_video
        clip_index = index % self.clips_per_video
        generator = torch.Generator().manual_seed(index + (0 if self.split == "train" else 10_000))

        base = torch.randn(self.clip_len, self.feature_dim, generator=generator) * 0.1
        labels = torch.zeros(self.video_num_frames, dtype=torch.float32)
        if self.split != "train" and video_index % 2 == 1 and clip_index == self.clips_per_video - 1:
            base = base + 1.5
            labels[-self.clip_len :] = 1.0

        start = clip_index * self.clip_len
        end = start + self.clip_len
        clip_labels = labels[start:end]
        return {
            "video_id": f"{self.split}_video_{video_index:03d}",
            "clip": base,
            "input_type": "features",
            "start": start,
            "end": end,
            "frame_indices": torch.arange(start, end, dtype=torch.long),
            "valid_mask": torch.ones(self.clip_len, dtype=torch.bool),
            "frame_labels": clip_labels,
            "video_num_frames": self.video_num_frames,
            "is_normal": torch.tensor(1.0 if self.split == "train" else float(video_index % 2 == 0)),
        }


def build_dataloaders(
    config: dict[str, Any],
    dry_run: bool = False,
) -> tuple[DataLoader[dict[str, Any]], DataLoader[dict[str, Any]]]:
    """Build train and evaluation dataloaders from config."""

    dataset_cfg = config["dataset"]
    training_cfg = config["training"]
    evaluation_cfg = config["evaluation"]
    clip_len = int(dataset_cfg["clip_len"])
    stride = int(dataset_cfg["stride"])
    sampling_rate = int(dataset_cfg["sampling_rate"])

    if dry_run:
        train_dataset = SyntheticShanghaiTechDataset(
            split="train",
            clip_len=clip_len,
            feature_dim=int(dataset_cfg["feature_dim"]),
            num_videos=int(config["dry_run"]["train_videos"]),
            clips_per_video=int(config["dry_run"]["train_clips_per_video"]),
        )
        eval_dataset = SyntheticShanghaiTechDataset(
            split="test",
            clip_len=clip_len,
            feature_dim=int(dataset_cfg["feature_dim"]),
            num_videos=int(config["dry_run"]["eval_videos"]),
            clips_per_video=int(config["dry_run"]["eval_clips_per_video"]),
        )
    else:
        frame_transform = None
        if dataset_cfg["input_type"] == "frames":
            frame_transform = build_frame_transform(dataset_cfg.get("transforms", {}))
        train_dataset = ShanghaiTechDataset(
            split_file=dataset_cfg["train_split_file"],
            mode="train",
            clip_len=clip_len,
            stride=stride,
            sampling_rate=sampling_rate,
            frame_transform=frame_transform,
            max_clips_per_video=dataset_cfg.get("max_train_clips_per_video"),
        )
        eval_dataset = ShanghaiTechDataset(
            split_file=dataset_cfg["test_split_file"],
            mode="test",
            clip_len=clip_len,
            stride=stride,
            sampling_rate=sampling_rate,
            frame_transform=frame_transform,
            max_clips_per_video=dataset_cfg.get("max_test_clips_per_video"),
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=int(training_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(training_cfg["num_workers"]),
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=int(evaluation_cfg["batch_size"]),
        shuffle=False,
        num_workers=int(evaluation_cfg["num_workers"]),
    )
    return train_loader, eval_loader
