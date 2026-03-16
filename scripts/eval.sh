#!/usr/bin/env bash
set -euo pipefail

python -m src.vad.pipelines.evaluate --config configs/shanghaitech_eval.yaml "$@"
