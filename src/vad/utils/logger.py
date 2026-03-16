"""Logging utilities."""

from __future__ import annotations

import logging
from pathlib import Path


def setup_logger(name: str, output_dir: str | Path | None = None) -> logging.Logger:
    """Create a console and optional file logger."""

    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if output_dir is not None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(Path(output_dir) / "run.log")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
