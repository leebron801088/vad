#!/usr/bin/env bash
set -euo pipefail

python -m src.vad.pipelines.train --config configs/shanghaitech_train.yaml "$@"
