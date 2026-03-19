"""Prepare ShanghaiTech manifests and extracted training frames for this project.

This helper handles the common official layout:
- training/videos/*.avi
- testing/frames/<video_id>/*
- testing/test_frame_mask/<video_id>.npy

It extracts training videos into frame folders and writes train/test manifests
compatible with `src.vad.datasets.ShanghaiTechDataset`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description="Prepare ShanghaiTech data manifests.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("/root/autodl-tmp/shanghaitech"),
        help="ShanghaiTech root directory.",
    )
    parser.add_argument(
        "--train-frames-dir",
        type=Path,
        default=Path("/root/autodl-tmp/shanghaitech/training/frames"),
        help="Directory to save extracted training frames.",
    )
    parser.add_argument(
        "--train-manifest",
        type=Path,
        default=Path("data/splits/train_manifest.json"),
        help="Output train manifest JSON path.",
    )
    parser.add_argument(
        "--test-manifest",
        type=Path,
        default=Path("data/splits/test_manifest.json"),
        help="Output test manifest JSON path.",
    )
    parser.add_argument(
        "--frame-ext",
        default="jpg",
        choices=["jpg", "png"],
        help="Output frame image extension for extracted training videos.",
    )
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="Skip training video extraction and only regenerate manifests.",
    )
    return parser.parse_args()


def _count_frames(frame_dir: Path) -> int:
    """Count frame files in one frame directory."""

    return sum(1 for p in frame_dir.iterdir() if p.is_file())


def extract_video_to_frames(video_path: Path, output_dir: Path, frame_ext: str) -> int:
    """Extract one video file into image frames.

    Returns the number of extracted frames.
    """

    output_dir.mkdir(parents=True, exist_ok=True)
    # Skip work if frames already exist.
    existing = _count_frames(output_dir)
    if existing > 0:
        return existing

    frame_index = 0
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            frame_rgb = frame.to_ndarray(format="rgb24")
            image = Image.fromarray(frame_rgb)
            frame_path = output_dir / f"{frame_index:06d}.{frame_ext}"
            image.save(frame_path)
            frame_index += 1

    if frame_index == 0:
        raise RuntimeError(f"No frames decoded from: {video_path}")
    return frame_index


def build_train_manifest(train_frames_dir: Path) -> list[dict]:
    """Build normal-only train manifest from extracted frame directories."""

    records: list[dict] = []
    frame_dirs = sorted([p for p in train_frames_dir.iterdir() if p.is_dir()])
    for frame_dir in frame_dirs:
        records.append(
            {
                "video_id": frame_dir.name,
                "subset": "train",
                "input_type": "frames",
                "frame_dir": str(frame_dir.resolve()),
                "num_frames": _count_frames(frame_dir),
                "is_normal": True,
                "label_path": None,
            }
        )
    return records


def _label_is_abnormal(label_path: Path) -> bool:
    """Check whether a test label file contains abnormal frames."""

    labels = np.load(label_path)
    return bool(np.any(labels > 0))


def build_test_manifest(test_frames_dir: Path, test_frame_mask_dir: Path) -> list[dict]:
    """Build test manifest from existing frame folders and frame masks."""

    records: list[dict] = []
    frame_dirs = sorted([p for p in test_frames_dir.iterdir() if p.is_dir()])
    for frame_dir in frame_dirs:
        video_id = frame_dir.name
        label_path = test_frame_mask_dir / f"{video_id}.npy"
        label_path_str = str(label_path.resolve()) if label_path.exists() else None
        is_normal = True
        if label_path.exists():
            is_normal = not _label_is_abnormal(label_path)

        records.append(
            {
                "video_id": video_id,
                "subset": "test",
                "input_type": "frames",
                "frame_dir": str(frame_dir.resolve()),
                "num_frames": _count_frames(frame_dir),
                "is_normal": is_normal,
                "label_path": label_path_str,
            }
        )
    return records


def dump_manifest(path: Path, records: list[dict]) -> None:
    """Write JSON manifest."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, indent=2), encoding="utf-8")


def main() -> None:
    """Prepare training frames and train/test manifests."""

    args = parse_args()
    root = args.dataset_root
    train_video_dir = root / "training" / "videos"
    test_frames_dir = root / "testing" / "frames"
    test_mask_dir = root / "testing" / "test_frame_mask"

    if not train_video_dir.exists():
        raise FileNotFoundError(f"Missing training videos directory: {train_video_dir}")
    if not test_frames_dir.exists():
        raise FileNotFoundError(f"Missing testing frames directory: {test_frames_dir}")

    if not args.skip_extract:
        video_files = sorted(train_video_dir.glob("*.avi"))
        if not video_files:
            raise RuntimeError(f"No .avi files found in: {train_video_dir}")
        total = len(video_files)
        print(f"Found {total} training videos under {train_video_dir}", flush=True)
        for idx, video_path in enumerate(video_files, start=1):
            video_id = video_path.stem
            out_dir = args.train_frames_dir / video_id
            print(f"[{idx}/{total}] extracting {video_id} -> {out_dir}", flush=True)
            frame_count = extract_video_to_frames(video_path=video_path, output_dir=out_dir, frame_ext=args.frame_ext)
            print(f"[{idx}/{total}] done {video_id}, frames={frame_count}", flush=True)
            sys.stdout.flush()

    train_records = build_train_manifest(args.train_frames_dir)
    test_records = build_test_manifest(test_frames_dir=test_frames_dir, test_frame_mask_dir=test_mask_dir)

    if not train_records:
        raise RuntimeError("Train manifest is empty. Check training frame extraction.")
    if not test_records:
        raise RuntimeError("Test manifest is empty. Check testing frames path.")

    dump_manifest(args.train_manifest, train_records)
    dump_manifest(args.test_manifest, test_records)

    print(f"Train videos: {len(train_records)}")
    print(f"Test videos: {len(test_records)}")
    print(f"Wrote: {args.train_manifest}")
    print(f"Wrote: {args.test_manifest}")


if __name__ == "__main__":
    main()
