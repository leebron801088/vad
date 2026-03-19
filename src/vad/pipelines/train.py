"""Training CLI."""

from __future__ import annotations

import argparse
import shutil
from copy import deepcopy
from pathlib import Path

import torch

from src.vad.datasets import build_dataloaders, load_prompt_file
from src.vad.engine import Evaluator, Trainer
from src.vad.models import build_model
from src.vad.utils import dump_config, load_config, seed_everything, setup_logger


def resolve_device(config: dict) -> torch.device:
    """Resolve execution device from config."""

    requested = config.get("device", "cpu")
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def apply_dry_run_overrides(config: dict) -> dict:
    """Force dry-runs to use offline-safe and memory-safe settings."""

    runtime_config = deepcopy(config)
    runtime_config["device"] = "cpu"
    clip_cfg = runtime_config.setdefault("model", {}).setdefault("clip", {})
    clip_cfg["backend"] = "dummy"
    clip_cfg["pretrained"] = None
    clip_cfg["embed_dim"] = min(int(clip_cfg.get("embed_dim", runtime_config["dataset"]["feature_dim"])), 128)
    adapter_cfg = runtime_config.setdefault("model", {}).setdefault("adapter", {})
    adapter_cfg["hidden_dim"] = min(int(adapter_cfg.get("hidden_dim", 256)), 256)
    boundary_cfg = runtime_config.setdefault("model", {}).setdefault("boundary", {})
    boundary_cfg["num_charts"] = min(int(boundary_cfg.get("num_charts", 8)), 6)
    boundary_cfg["tangent_dim"] = min(int(boundary_cfg.get("tangent_dim", 32)), 32)
    return runtime_config


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description="Train the normal-only VAD model.")
    parser.add_argument("--config", required=True, help="Path to a YAML config.")
    parser.add_argument("--dry-run", action="store_true", help="Run a tiny synthetic training loop.")
    parser.add_argument(
        "--resume",
        default=None,
        help=(
            "Resume from a checkpoint path. Use 'auto' to load "
            "<output_dir>/checkpoints/last.pt when available."
        ),
    )
    parser.add_argument(
        "--reset-output",
        action="store_true",
        help="Delete existing output_dir contents before starting a fresh training run.",
    )
    return parser.parse_args()


def reset_output_dir(output_dir: Path) -> None:
    """Remove stale logs, checkpoints, and tensorboard files for a clean run."""

    if output_dir.exists():
        shutil.rmtree(output_dir)


def main() -> None:
    """CLI main function."""

    args = parse_args()
    config = load_config(args.config)
    if args.dry_run:
        config = apply_dry_run_overrides(config)
    seed_everything(int(config["seed"]))
    output_dir = Path(config["output_dir"])
    if args.reset_output or bool(config.get("logging", {}).get("reset_output_dir", False)):
        reset_output_dir(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dump_config(config, output_dir / "resolved_config.yaml")
    logger = setup_logger("vad.train", output_dir=output_dir, overwrite=True)

    normal_prompts = load_prompt_file(config["text"]["normal_prompts"]).prompts
    abnormal_prompts = load_prompt_file(config["text"]["abnormal_prompts"]).prompts
    device = resolve_device(config)

    model = build_model(config, normal_prompts=normal_prompts, abnormal_prompts=abnormal_prompts).to(device)
    train_loader, eval_loader = build_dataloaders(config, dry_run=args.dry_run)
    evaluator = Evaluator(model=model, device=device, logger=logger)
    trainer = Trainer(model=model, config=config, device=device, logger=logger)
    resume_path: str | None = args.resume
    if resume_path == "auto":
        auto_path = output_dir / "checkpoints" / "last.pt"
        resume_path = str(auto_path) if auto_path.exists() else None
        if resume_path is None:
            logger.info("Auto-resume requested but no checkpoint found at %s", auto_path)

    metrics = trainer.fit(
        train_loader,
        eval_loader=eval_loader,
        evaluator=evaluator,
        dry_run=args.dry_run,
        resume_path=resume_path,
    )
    logger.info("Training finished with metrics: %s", metrics)


if __name__ == "__main__":
    main()
