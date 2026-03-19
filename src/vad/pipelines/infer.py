"""Inference CLI."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.vad.datasets import build_dataloaders, load_prompt_file
from src.vad.engine import Inferencer
from src.vad.models import build_model
from src.vad.pipelines.train import apply_dry_run_overrides, resolve_device
from src.vad.utils import load_checkpoint, load_config, seed_everything, setup_logger


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description="Run inference with the normal-only VAD model.")
    parser.add_argument("--config", required=True, help="Path to a YAML config.")
    parser.add_argument("--checkpoint", default=None, help="Optional checkpoint path.")
    parser.add_argument("--output", default=None, help="Optional JSON output path.")
    parser.add_argument("--dry-run", action="store_true", help="Run a tiny synthetic inference loop.")
    return parser.parse_args()


def main() -> None:
    """CLI main function."""

    args = parse_args()
    config = load_config(args.config)
    if args.dry_run:
        config = apply_dry_run_overrides(config)
    seed_everything(int(config["seed"]))
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("vad.infer", output_dir=output_dir, overwrite=True)

    normal_prompts = load_prompt_file(config["text"]["normal_prompts"]).prompts
    abnormal_prompts = load_prompt_file(config["text"]["abnormal_prompts"]).prompts
    device = resolve_device(config)

    model = build_model(config, normal_prompts=normal_prompts, abnormal_prompts=abnormal_prompts).to(device)
    checkpoint_path = args.checkpoint or config.get("inference", {}).get("checkpoint")
    if checkpoint_path and not args.dry_run and Path(checkpoint_path).exists():
        checkpoint = load_checkpoint(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model"])

    _, eval_loader = build_dataloaders(config, dry_run=args.dry_run)
    inferencer = Inferencer(model=model, device=device, logger=logger)
    output_path = args.output or config.get("inference", {}).get("output_path")
    predictions = inferencer.run(eval_loader, output_path=output_path, dry_run=args.dry_run)
    logger.info("Inference finished on %s clips.", len(predictions))


if __name__ == "__main__":
    main()
