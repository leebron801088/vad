"""Build simple ShanghaiTech JSON manifests from frame folders or feature files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create ShanghaiTech split manifests.")
    parser.add_argument("--input-root", required=True, help="Root containing per-video folders or feature files.")
    parser.add_argument("--output", required=True, help="Output JSON manifest path.")
    parser.add_argument("--subset", required=True, choices=["train", "test"], help="Dataset subset.")
    parser.add_argument("--input-type", required=True, choices=["frames", "features"], help="Source format.")
    parser.add_argument("--label-root", default=None, help="Optional label directory for test videos.")
    parser.add_argument("--normal-only", action="store_true", help="Mark every record as normal.")
    return parser.parse_args()


def count_frames(path: Path) -> int:
    return len([item for item in path.iterdir() if item.is_file()])


def count_feature_frames(path: Path) -> int:
    """Infer the number of frames stored in a feature file."""

    if path.suffix.lower() == ".npy":
        return int(np.load(path, mmap_mode="r").shape[0])
    tensor = torch.load(path, map_location="cpu")
    return int(tensor.shape[0])


def main() -> None:
    args = parse_args()
    root = Path(args.input_root)
    label_root = Path(args.label_root) if args.label_root else None
    records = []

    if args.input_type == "frames":
        sources = sorted([item for item in root.iterdir() if item.is_dir()])
    else:
        sources = sorted([item for item in root.iterdir() if item.suffix.lower() in {".npy", ".pt", ".pth"}])

    for source in sources:
        video_id = source.stem
        label_path = None
        if label_root is not None:
            candidate = label_root / f"{video_id}.npy"
            if candidate.exists():
                label_path = str(candidate)
        records.append(
            {
                "video_id": video_id,
                "subset": args.subset,
                "input_type": args.input_type,
                "frame_dir": str(source) if args.input_type == "frames" else None,
                "feature_path": str(source) if args.input_type == "features" else None,
                "num_frames": count_frames(source) if args.input_type == "frames" else count_feature_frames(source),
                "is_normal": bool(args.normal_only),
                "label_path": label_path,
            }
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
