"""Loss smoke tests."""

from __future__ import annotations

from torch.utils.data import DataLoader

from src.vad.losses import build_losses, compute_total_loss
from src.vad.models import build_model


def test_loss_scalar(base_config: dict, prompt_lists: tuple[list[str], list[str]], synthetic_dataset) -> None:
    normal_prompts, abnormal_prompts = prompt_lists
    model = build_model(base_config, normal_prompts=normal_prompts, abnormal_prompts=abnormal_prompts)
    batch = next(iter(DataLoader(synthetic_dataset, batch_size=2)))
    outputs = model(batch)
    losses = build_losses(base_config)
    total_loss, metrics = compute_total_loss(outputs, batch, losses, base_config)

    assert total_loss.ndim == 0
    assert total_loss.item() >= 0.0
    assert "loss_total" in metrics
