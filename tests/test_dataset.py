"""Dataset smoke tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.vad.datasets import ShanghaiTechDataset, load_prompt_file


def test_prompt_loader_groups(repo_root: Path) -> None:
    prompts = load_prompt_file(repo_root / "data" / "prompts" / "normal_prompts.txt")
    assert len(prompts.prompts) > 0
    assert "normal_single_person" in prompts.categories
    assert "normal_scene" in prompts.categories


def test_shanghaitech_feature_dataset(tmp_path: Path) -> None:
    train_features = np.random.randn(12, 512).astype(np.float32)
    test_features = np.random.randn(10, 512).astype(np.float32)
    labels = np.zeros(10, dtype=np.float32)
    labels[-3:] = 1.0

    train_path = tmp_path / "train.npy"
    test_path = tmp_path / "test.npy"
    label_path = tmp_path / "test_labels.npy"
    np.save(train_path, train_features)
    np.save(test_path, test_features)
    np.save(label_path, labels)

    manifest = [
        {
            "video_id": "Train001",
            "subset": "train",
            "input_type": "features",
            "feature_path": str(train_path),
            "num_frames": 12,
            "is_normal": True,
        },
        {
            "video_id": "Test001",
            "subset": "test",
            "input_type": "features",
            "feature_path": str(test_path),
            "label_path": str(label_path),
            "num_frames": 10,
            "is_normal": False,
        },
    ]
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    train_dataset = ShanghaiTechDataset(
        split_file=manifest_path,
        mode="train",
        clip_len=4,
        stride=2,
        sampling_rate=1,
    )
    test_dataset = ShanghaiTechDataset(
        split_file=manifest_path,
        mode="test",
        clip_len=4,
        stride=2,
        sampling_rate=1,
    )

    train_sample = train_dataset[0]
    test_sample = test_dataset[-1]
    assert train_sample["clip"].shape == (4, 512)
    assert train_sample["is_normal"].item() == 1.0
    assert test_sample["clip"].shape == (4, 512)
    assert test_sample["frame_labels"].shape[0] == 4
