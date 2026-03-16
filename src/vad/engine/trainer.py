"""Training loop implementation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # pragma: no cover - optional at runtime.
    SummaryWriter = None

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional at runtime.
    def tqdm(iterable, **_kwargs):
        return iterable

from src.vad.losses import build_losses, compute_total_loss
from src.vad.utils import load_checkpoint, save_checkpoint


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Recursively move tensors in a batch dictionary to the target device."""

    result: dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            result[key] = value.to(device)
        else:
            result[key] = value
    return result


def build_optimizer(config: dict[str, Any], model: torch.nn.Module) -> torch.optim.Optimizer:
    """Build the default optimizer."""

    optimizer_cfg = config["optimizer"]
    if optimizer_cfg.get("name", "adamw").lower() != "adamw":
        raise ValueError("Only AdamW is implemented in this engineering baseline.")
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    return AdamW(
        parameters,
        lr=float(optimizer_cfg["lr"]),
        weight_decay=float(optimizer_cfg["weight_decay"]),
    )


def build_scheduler(config: dict[str, Any], optimizer: torch.optim.Optimizer):
    """Build the default scheduler."""

    scheduler_cfg = config["scheduler"]
    if scheduler_cfg.get("name", "cosine").lower() != "cosine":
        raise ValueError("Only cosine scheduling is implemented in this engineering baseline.")
    return CosineAnnealingLR(
        optimizer,
        T_max=max(1, int(config["training"]["epochs"])),
        eta_min=float(scheduler_cfg["min_lr"]),
    )


class Trainer:
    """Training runner with checkpointing and optional evaluation."""

    def __init__(
        self,
        model: torch.nn.Module,
        config: dict[str, Any],
        device: torch.device,
        logger,
    ) -> None:
        self.model = model
        self.config = config
        self.device = device
        self.logger = logger
        self.losses = build_losses(config)
        self.optimizer = build_optimizer(config, model)
        self.scheduler = build_scheduler(config, self.optimizer)
        self.output_dir = Path(config["output_dir"])
        self.writer = (
            SummaryWriter(log_dir=str(self.output_dir / "tensorboard"))
            if config["logging"]["tensorboard"] and SummaryWriter is not None
            else None
        )

    def _resume_training_state(self, resume_path: str | Path) -> tuple[int, float, dict[str, float]]:
        """Restore model and optimizer state from a training checkpoint."""

        checkpoint = load_checkpoint(resume_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model"])

        optimizer_state = checkpoint.get("optimizer")
        if optimizer_state is not None:
            self.optimizer.load_state_dict(optimizer_state)

        scheduler_state = checkpoint.get("scheduler")
        if scheduler_state is not None:
            self.scheduler.load_state_dict(scheduler_state)

        last_epoch = int(checkpoint.get("epoch", 0))
        best_metric = float(checkpoint.get("best_metric", float("-inf")))
        best_metrics_raw = checkpoint.get("best_metrics", checkpoint.get("metrics", {}))
        best_metrics = {
            str(key): float(value)
            for key, value in best_metrics_raw.items()
            if isinstance(value, (int, float))
        }
        self.logger.info(
            "Resumed training state from %s (last_epoch=%s, best_metric=%.6f)",
            resume_path,
            last_epoch,
            best_metric,
        )
        return last_epoch + 1, best_metric, best_metrics

    def train_one_epoch(self, loader, epoch: int, dry_run: bool = False) -> dict[str, float]:
        """Run one training epoch."""

        self.model.train()
        running: dict[str, float] = {}
        max_batches = int(self.config["dry_run"]["max_batches"]) if dry_run else None

        for batch_index, batch in enumerate(tqdm(loader, desc=f"train-{epoch}", leave=False)):
            if max_batches is not None and batch_index >= max_batches:
                break

            batch = move_batch_to_device(batch, self.device)
            self.optimizer.zero_grad(set_to_none=True)
            outputs = self.model(batch)
            total_loss, loss_metrics = compute_total_loss(outputs, batch, self.losses, self.config)
            total_loss.backward()

            grad_clip_norm = float(self.config["training"]["grad_clip_norm"])
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip_norm)
            self.optimizer.step()

            for key, value in loss_metrics.items():
                running[key] = running.get(key, 0.0) + value

        num_steps = max(1, min(len(loader), max_batches if max_batches is not None else len(loader)))
        metrics = {key: value / num_steps for key, value in running.items()}
        metrics["lr"] = float(self.optimizer.param_groups[0]["lr"])
        return metrics

    def fit(
        self,
        train_loader,
        eval_loader=None,
        evaluator=None,
        dry_run: bool = False,
        resume_path: str | Path | None = None,
    ) -> dict[str, float]:
        """Train for the configured number of epochs and save best checkpoints."""

        epochs = 1 if dry_run else int(self.config["training"]["epochs"])
        best_metric = float("-inf")
        best_metrics: dict[str, float] = {}
        start_epoch = 1

        if resume_path is not None:
            if dry_run:
                self.logger.info("Ignoring resume checkpoint in dry-run mode: %s", resume_path)
            else:
                start_epoch, best_metric, best_metrics = self._resume_training_state(resume_path)

        if start_epoch > epochs:
            self.logger.info(
                "Resume checkpoint epoch exceeds configured epochs (%s > %s). Nothing to train.",
                start_epoch,
                epochs,
            )
            return best_metrics

        for epoch in range(start_epoch, epochs + 1):
            train_metrics = self.train_one_epoch(train_loader, epoch=epoch, dry_run=dry_run)
            self.scheduler.step()
            self.logger.info("Epoch %s train metrics: %s", epoch, train_metrics)

            if self.writer is not None:
                for key, value in train_metrics.items():
                    self.writer.add_scalar(f"train/{key}", value, epoch)

            eval_metrics: dict[str, float] = {}
            if eval_loader is not None and evaluator is not None:
                eval_metrics = evaluator.evaluate(eval_loader, dry_run=dry_run)
                self.logger.info("Epoch %s eval metrics: %s", epoch, eval_metrics)
                if self.writer is not None:
                    for key, value in eval_metrics.items():
                        self.writer.add_scalar(f"eval/{key}", value, epoch)

            score = eval_metrics.get("frame_auc")
            if score is None or score != score:
                score = -train_metrics["loss_total"]
            if score > best_metric:
                best_metric = score
                best_metrics = {**train_metrics, **eval_metrics}
                save_checkpoint(
                    {
                        "model": self.model.state_dict(),
                        "optimizer": self.optimizer.state_dict(),
                        "scheduler": self.scheduler.state_dict(),
                        "config": self.config,
                        "epoch": epoch,
                        "metrics": best_metrics,
                        "best_metric": best_metric,
                        "best_metrics": best_metrics,
                    },
                    self.output_dir / "checkpoints" / "best.pt",
                )

            epoch_metrics = {**train_metrics, **eval_metrics}
            save_checkpoint(
                {
                    "model": self.model.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "scheduler": self.scheduler.state_dict(),
                    "config": self.config,
                    "epoch": epoch,
                    "metrics": epoch_metrics,
                    "best_metric": best_metric,
                    "best_metrics": best_metrics,
                },
                self.output_dir / "checkpoints" / "last.pt",
            )

        if self.writer is not None:
            self.writer.close()
        return best_metrics
