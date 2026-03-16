#!/usr/bin/env bash
set -euo pipefail

python -m src.vad.pipelines.infer --config configs/shanghaitech_eval.yaml "$@"
