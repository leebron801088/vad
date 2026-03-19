# STB-AD: Stable Tangent Boundary for Normal-Only Video Anomaly Detection

## 1. Project Introduction

This repository implements a normal-only video anomaly detection framework for ShanghaiTech. Training is strictly limited to normal training videos. The current main method is **STB-AD**: a stable tangent-boundary construction that learns local normal charts, tangent subspaces, bounded normal regions, and stable temporal transport using only normal video clips.

Training does not use abnormal videos, abnormal labels, weak supervision, pseudo-abnormal data, synthetic anomaly generation, or skeleton / pose / keypoint features.

## 2. Method Overview

The current engineering research direction is:

- CLIP visual encoder wrapper for raw frames or pre-extracted features
- CLIP text encoder wrapper for normal and abnormal prompt priors
- Event evolution temporal encoder with semantic-state and delta branches
- Stable tangent-boundary modeling over normal video tokens
- Local chart assignment, tangent projection, and bounded normal radius modeling
- Cross-time transport consistency inside learned tangent charts
- Auxiliary semantic alignment with normal prompts and abnormal text repulsion
- Auxiliary semantic manifold approximation over normal text anchors

The final anomaly score is dominated by geometric boundary violation and temporal instability:

```python
anomaly_score = (
    alpha * (1 - normality_score)
    + beta * abnormal_similarity_score
    + gamma * manifold_residual
    + delta * evolution_score
    + eta * boundary_residual
    + theta * boundary_overflow
    + iota * transport_error
    + kappa * chart_switch
)
```

### STB-AD intuition

Instead of treating normality as proximity to a few isolated prompts or prototypes, STB-AD models normal behavior as a union of **local tangent charts**. Each chart contains:

- a normal center `mu_k`
- a tangent basis `U_k`
- a bounded normal radius `r_k`
- a local temporal transport map

A token becomes anomalous when it:

- stays far from every local tangent subspace
- exceeds the bounded normal radius inside the tangent coordinates
- evolves in time in a way that local transport cannot explain
- switches charts too abruptly across neighboring frames

## 3. Repository Structure

- `configs/`: base config plus ShanghaiTech train/eval configs
- `data/prompts/`: normal and abnormal prompt files
- `data/splits/`: manifest specification for train/test split files
- `scripts/`: shell wrappers for train, eval, infer, and smoke tests
- `tools/`: manifest generation, text feature caching, and frame feature extraction helpers
- `src/vad/datasets/`: ShanghaiTech dataset reader, prompt loader, frame/feature loaders
- `src/vad/models/`: CLIP wrappers, temporal modules, manifold approximation, stable boundary modeling, scoring, main model
- `src/vad/losses/`: normal-only losses, stable boundary losses, manifold loss, temporal consistency loss
- `src/vad/engine/`: training, evaluation, and inference runners
- `src/vad/pipelines/`: CLI entrypoints
- `tests/`: smoke tests for import, forward, loss, train step, and eval step
- `outputs/`: checkpoints, tensorboard logs, and inference artifacts

## 4. Environment Setup

Python 3.10+ is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional editable install:

```bash
pip install -e .
```

## 5. Dataset Preparation (ShanghaiTech)

Dataset paths are fully configurable. Nothing is hard-coded.

The code supports two data modes:

- Raw frames: each video is a directory of sorted image frames
- Pre-extracted features: each video is a `.npy` or `.pt` tensor with shape `[num_frames, feature_dim]`

Expected usage:

1. Upload ShanghaiTech to your server.
2. Create train/test manifest JSON files following [data/splits/README.md](data/splits/README.md).
3. For the common official layout (`training/videos/*.avi`, `testing/frames/*`), run:

```bash
python tools/prepare_shanghaitech.py --dataset-root /root/autodl-tmp/shanghaitech
```

4. Set `dataset.train_split_file`, `dataset.test_split_file`, and `dataset.input_type` in config.
5. Keep the train manifest normal-only.

For evaluation, each test record can provide `label_path` containing frame-level labels used to compute AUC.

## 6. Prompt Files

- [data/prompts/normal_prompts.txt](data/prompts/normal_prompts.txt): normal surveillance behavior descriptions
- [data/prompts/abnormal_prompts.txt](data/prompts/abnormal_prompts.txt): abnormal text priors used only for semantic separation and anomaly scoring

Prompt loader behavior:

- Reads English prompts line by line
- Supports category headers starting with `#`
- Ignores empty lines
- Keeps abnormal prompts strictly at text level and never as video supervision

## 7. Config Files

Main config groups:

- `dataset`: split manifests, input type, clip length, stride, sampling rate, feature dimension
- `text`: prompt file paths and text feature caching behavior
- `model.clip`: OpenCLIP or dummy backend, freezing behavior, embedding dimension
- `model.temporal`: `transformer` or `event_evolution`
- `model.manifold`: auxiliary semantic manifold approximation
- `model.boundary`: number of charts, tangent dimension, assignment temperature, radius initialization, diversity margin
- `model.scoring`: semantic weights plus stable-boundary scoring weights
- `losses`: boundary, transport, semantic, manifold, and temporal losses
- `optimizer`, `scheduler`: optimization hyperparameters
- `training`, `evaluation`: dataloader and loop parameters
- `logging`: tensorboard switch
- `inference`: checkpoint and prediction output path

## 8. Training

Dry-run without ShanghaiTech:

```bash
python -m src.vad.pipelines.train --config configs/base.yaml --dry-run
```

Real training on a GPU server after uploading data and manifests:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m src.vad.pipelines.train --config configs/shanghaitech_train.yaml --reset-output
```

Important: the train manifest must contain only normal videos.

## 9. Evaluation

Dry-run:

```bash
python -m src.vad.pipelines.evaluate --config configs/shanghaitech_eval.yaml --dry-run
```

Real evaluation:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m src.vad.pipelines.evaluate --config configs/shanghaitech_eval.yaml --checkpoint outputs/shanghaitech_train/checkpoints/best.pt
```

## 10. Inference

Dry-run:

```bash
python -m src.vad.pipelines.infer --config configs/shanghaitech_eval.yaml --dry-run
```

Real inference:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m src.vad.pipelines.infer --config configs/shanghaitech_eval.yaml --checkpoint outputs/shanghaitech_train/checkpoints/best.pt --output outputs/shanghaitech_eval/inference/predictions.json
```

## 11. Smoke Test

```bash
python -m pytest tests -q
python -m src.vad.pipelines.train --config configs/base.yaml --dry-run
python -m src.vad.pipelines.evaluate --config configs/shanghaitech_eval.yaml --dry-run
```

## 12. Current Implementation Notes

### Stable tangent-boundary construction

The stable boundary module is implemented in `src/vad/models/stable_boundary.py`. The current implementation learns:

- chart centers
- orthonormal tangent bases via QR re-orthogonalization
- bounded normal radii
- local temporal transport maps
- soft chart assignment and chart diversity regularization

Per-token anomaly evidence is decomposed into:

- `boundary_residual`: orthogonal distance to the local tangent subspace
- `boundary_overflow`: radius overflow in tangent coordinates
- `transport_error`: local temporal transport mismatch
- `chart_switch`: instability of chart assignment across time

### Semantic manifold approximation

The semantic manifold module remains an auxiliary engineering approximation rather than a paper-complete manifold learner. The implemented baseline:

- builds a kNN graph over normal text anchors
- reconstructs a local projection using weighted Top-K anchor reconstruction
- defines `manifold_residual = 1 - cosine(video_embedding, manifold_projection)`
- uses residual as an auxiliary regularizer and anomaly component

### Event evolution network

The event evolution module remains the temporal backbone:

- semantic-state branch: temporal transformer over frame semantics
- dynamic-change branch: transformer over frame deltas
- fusion: learned gate over state and delta tokens
- auxiliary loss: temporal smoothness plus state-delta alignment

### Abnormal prompts

Abnormal prompts are used only as text priors. No abnormal video, abnormal label, weak label, or pseudo abnormal data is used in training.

## 13. Known Limitations

- The default `base.yaml` uses a dummy CLIP backend so dry-runs work offline and without downloading model weights.
- The current stable boundary method is a strong engineering research prototype, not yet a fully benchmarked final paper system.
- The semantic manifold module is still an auxiliary text-anchor approximation rather than a data-driven normal manifold learner.
- Top-tier performance will still depend on stronger prompt design, careful hyperparameter tuning, and full GPU training.

## 14. Suggested Next Experiments

- Improve prompt specificity for ShanghaiTech scenes
- Unfreeze late visual layers or add a stronger video adapter
- Increase `model.boundary.num_charts` and `tangent_dim` for full GPU runs
- Run ablations on boundary-only, transport-only, and semantic-only variants
- Add memory-bank or clustering-based chart initialization from normal video tokens
- Evaluate on additional normal-only VAD benchmarks
