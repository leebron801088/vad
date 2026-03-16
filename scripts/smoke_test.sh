#!/usr/bin/env bash
set -euo pipefail

python -m pytest tests -q
python -m src.vad.pipelines.train --config configs/base.yaml --dry-run
python -m src.vad.pipelines.evaluate --config configs/shanghaitech_eval.yaml --dry-run
python -m src.vad.pipelines.infer --config configs/shanghaitech_eval.yaml --dry-run
