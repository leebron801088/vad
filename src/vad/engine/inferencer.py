"""Inference loop implementation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional at runtime.
    def tqdm(iterable, **_kwargs):
        return iterable

from src.vad.engine.trainer import move_batch_to_device


class Inferencer:
    """Run model inference and export anomaly scores."""

    def __init__(self, model: torch.nn.Module, device: torch.device, logger) -> None:
        self.model = model
        self.device = device
        self.logger = logger

    def run(self, loader, output_path: str | Path | None = None, dry_run: bool = False) -> list[dict[str, Any]]:
        """Run inference over a dataloader and optionally save results to JSON."""

        self.model.eval()
        predictions: list[dict[str, Any]] = []
        max_batches = int(self.model.config["dry_run"]["max_batches"]) if dry_run else None

        with torch.no_grad():
            for batch_index, batch in enumerate(tqdm(loader, desc="infer", leave=False)):
                if max_batches is not None and batch_index >= max_batches:
                    break

                batch = move_batch_to_device(batch, self.device)
                outputs = self.model(batch)
                frame_scores = outputs["frame_anomaly_score"].detach().cpu().tolist()
                clip_scores = outputs["clip_anomaly_score"].detach().cpu().tolist()
                valid_mask = batch["valid_mask"].detach().cpu().tolist()
                frame_indices = batch["frame_indices"].detach().cpu().tolist()

                for item_index, video_id in enumerate(batch["video_id"]):
                    predictions.append(
                        {
                            "video_id": video_id,
                            "clip_score": clip_scores[item_index],
                            "frame_indices": frame_indices[item_index],
                            "valid_mask": valid_mask[item_index],
                            "frame_scores": frame_scores[item_index],
                        }
                    )

        if output_path is not None:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(predictions, indent=2), encoding="utf-8")
        return predictions
