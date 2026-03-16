"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.vad.datasets import SyntheticShanghaiTechDataset, load_prompt_file
from src.vad.utils import load_config


@pytest.fixture()
def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture()
def base_config(tmp_path: Path, repo_root: Path) -> dict:
    config = load_config(repo_root / "configs" / "base.yaml")
    config["output_dir"] = str(tmp_path / "outputs")
    config["logging"]["tensorboard"] = False
    return config


@pytest.fixture()
def prompt_lists(repo_root: Path) -> tuple[list[str], list[str]]:
    normal = load_prompt_file(repo_root / "data" / "prompts" / "normal_prompts.txt").prompts
    abnormal = load_prompt_file(repo_root / "data" / "prompts" / "abnormal_prompts.txt").prompts
    return normal, abnormal


@pytest.fixture()
def synthetic_dataset(base_config: dict) -> SyntheticShanghaiTechDataset:
    return SyntheticShanghaiTechDataset(
        split="train",
        clip_len=int(base_config["dataset"]["clip_len"]),
        feature_dim=int(base_config["dataset"]["feature_dim"]),
        num_videos=2,
        clips_per_video=2,
    )
