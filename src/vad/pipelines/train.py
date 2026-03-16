"""Training CLI."""

from __future__ import annotations

import argparse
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
    return parser.parse_args()


def main() -> None:
    """CLI main function."""

    args = parse_args()
    config = load_config(args.config)
    seed_everything(int(config["seed"]))
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    dump_config(config, output_dir / "resolved_config.yaml")
    logger = setup_logger("vad.train", output_dir=output_dir)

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
