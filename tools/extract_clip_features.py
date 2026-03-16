"""Extract framewise CLIP features from frame directories listed in a manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.vad.datasets.transforms import build_frame_transform
from src.vad.datasets.video_loader import load_frame_clip
from src.vad.models import build_model
from src.vad.utils import load_config, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract CLIP features from raw frames.")
    parser.add_argument("--config", required=True, help="Config file path.")
    parser.add_argument("--manifest", required=True, help="JSON manifest with frame directories.")
    parser.add_argument("--output-dir", required=True, help="Directory where features will be saved.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed_everything(int(config["seed"]))
    transform = build_frame_transform(config["dataset"].get("transforms", {}))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(config, normal_prompts=[], abnormal_prompts=[])
    model.eval()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    with torch.no_grad():
        for item in manifest:
            frame_dir = item["frame_dir"]
            num_frames = int(item["num_frames"])
            clip, _, _ = load_frame_clip(frame_dir, start=0, clip_len=num_frames, sampling_rate=1, transform=transform)
            clip = clip.unsqueeze(0)
            features = model.encode_video(clip, input_type="frames").squeeze(0).cpu().numpy()
            np.save(output_dir / f"{item['video_id']}.npy", features)


if __name__ == "__main__":
    main()
