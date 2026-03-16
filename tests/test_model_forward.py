"""Model forward smoke tests."""

from __future__ import annotations

from torch.utils.data import DataLoader

from src.vad.models import build_model


def test_model_forward(base_config: dict, prompt_lists: tuple[list[str], list[str]], synthetic_dataset) -> None:
    normal_prompts, abnormal_prompts = prompt_lists
    model = build_model(base_config, normal_prompts=normal_prompts, abnormal_prompts=abnormal_prompts)
    batch = next(iter(DataLoader(synthetic_dataset, batch_size=2)))
    outputs = model(batch)

    assert outputs["clip_anomaly_score"].shape[0] == 2
    assert outputs["frame_anomaly_score"].shape[1] == int(base_config["dataset"]["clip_len"])
    assert outputs["pooled_video"].shape[-1] == int(base_config["model"]["clip"]["embed_dim"])
