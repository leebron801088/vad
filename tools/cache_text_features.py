"""Cache prompt features from the configured text encoder."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.vad.datasets import load_prompt_file
from src.vad.models import build_model
from src.vad.utils import load_config, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cache normal and abnormal prompt features.")
    parser.add_argument("--config", required=True, help="Config file path.")
    parser.add_argument("--output", required=True, help="Output .pt path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed_everything(int(config["seed"]))
    normal_prompts = load_prompt_file(config["text"]["normal_prompts"]).prompts
    abnormal_prompts = load_prompt_file(config["text"]["abnormal_prompts"]).prompts
    model = build_model(config, normal_prompts=normal_prompts, abnormal_prompts=abnormal_prompts)
    model.cache_text_features(force=True)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "normal_prompts": normal_prompts,
            "abnormal_prompts": abnormal_prompts,
            "normal_features": model._normal_text_features.cpu(),
            "abnormal_features": model._abnormal_text_features.cpu(),
        },
        output_path,
    )


if __name__ == "__main__":
    main()
