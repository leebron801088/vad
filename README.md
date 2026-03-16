# Normal-Only Video Anomaly Detection with CLIP and Semantic Manifold Modeling

## 1. Project Introduction

This repository implements a normal-only video anomaly detection framework for ShanghaiTech. Training is strictly limited to normal training videos. The model aligns video clips with normal text prompts, optionally repels abnormal text prompts as text-only priors, and evaluates on ShanghaiTech test videos with frame-level AUC.

Training does not use abnormal videos, abnormal labels, weak supervision, pseudo-abnormal data, synthetic anomaly generation, or skeleton / pose / keypoint features.

## 2. Method Overview

The engineering baseline follows the requested research direction:

- CLIP visual encoder wrapper for raw frames
- CLIP text encoder wrapper for prompt embeddings
- Temporal Transformer semantic-state modeling
- Event evolution temporal encoder with semantic-state and delta branches
- Top-K / Soft Top-K semantic assignment
- Abnormal text semantic repulsion
- Semantic manifold regularization over normal prompt anchors
- Unified anomaly score:

```python
anomaly_score = alpha * (1 - normality_score) + beta * abnormal_similarity_score + gamma * manifold_residual + delta * evolution_score
```

## 3. Repository Structure

- `configs/`: base config, train/eval configs, and ablation configs
- `data/prompts/`: normal and abnormal prompt files
- `data/splits/`: manifest specification for train/test split files
- `scripts/`: shell wrappers for train, eval, infer, and smoke tests
- `tools/`: manifest generation, text feature caching, and frame feature extraction helpers
- `src/vad/datasets/`: ShanghaiTech dataset reader, prompt loader, frame/feature loaders
- `src/vad/models/`: CLIP wrappers, temporal modules, manifold approximation, scoring, main model
- `src/vad/losses/`: contrastive, Soft Top-K, abnormal repulsion, manifold, temporal consistency losses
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

1. Upload ShanghaiTech to your server later.
2. Create train/test manifest JSON files following [data/splits/README.md](/Users/jameslee/Downloads/codex_markdown_pack/data/splits/README.md).
3. Set `dataset.train_split_file`, `dataset.test_split_file`, and `dataset.input_type` in config.
4. Keep the train manifest normal-only.

For evaluation, each test record can provide `label_path` containing frame-level labels used to compute AUC.

## 6. Prompt Files

- [data/prompts/normal_prompts.txt](/Users/jameslee/Downloads/codex_markdown_pack/data/prompts/normal_prompts.txt): normal surveillance behavior descriptions
- [data/prompts/abnormal_prompts.txt](/Users/jameslee/Downloads/codex_markdown_pack/data/prompts/abnormal_prompts.txt): abnormal text priors used only for semantic repulsion and anomaly scoring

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
- `model.manifold`: manifold approximation method and neighborhood size
- `model.scoring`: Top-K settings and anomaly score weights
- `losses`: loss switches and weights for ablations
- `optimizer`, `scheduler`: optimization hyperparameters
- `training`, `evaluation`: dataloader and loop parameters
- `logging`: tensorboard switch
- `inference`: checkpoint and prediction output path

## 8. Training

Dry-run without ShanghaiTech:

```bash
python -m src.vad.pipelines.train --config configs/base.yaml --dry-run
```

Real training on server after uploading data and manifests:

```bash
python -m src.vad.pipelines.train --config configs/shanghaitech_train.yaml
```

Important: the train manifest must contain only normal videos.

## 9. Evaluation

Dry-run:

```bash
python -m src.vad.pipelines.evaluate --config configs/shanghaitech_eval.yaml --dry-run
```

Real evaluation:

```bash
python -m src.vad.pipelines.evaluate --config configs/shanghaitech_eval.yaml --checkpoint outputs/shanghaitech_train/checkpoints/best.pt
```

## 10. Inference

Dry-run:

```bash
python -m src.vad.pipelines.infer --config configs/shanghaitech_eval.yaml --dry-run
```

Real inference:

```bash
python -m src.vad.pipelines.infer --config configs/shanghaitech_eval.yaml --checkpoint outputs/shanghaitech_train/checkpoints/best.pt --output outputs/shanghaitech_eval/inference/predictions.json
```

## 11. Dry Run / Smoke Test

```bash
python -m pytest tests -q
python -m src.vad.pipelines.train --config configs/base.yaml --dry-run
python -m src.vad.pipelines.evaluate --config configs/shanghaitech_eval.yaml --dry-run
python -m src.vad.pipelines.infer --config configs/shanghaitech_eval.yaml --dry-run
```

## 12. Current Implementation vs. Theory

### Semantic manifold

The semantic manifold module is currently an engineering approximation rather than a paper-complete manifold learner. The implemented baseline:

- builds a kNN graph over normal text anchors
- reconstructs a local projection using weighted Top-K anchor reconstruction
- defines `manifold_residual = 1 - cosine(video_embedding, manifold_projection)`
- uses residual both as a regularizer and as part of the anomaly score

The interface is prepared for `knn_manifold_projection`, `weighted_anchor_reconstruction`, and `laplacian_regularization`.

### Event evolution network

The event evolution module is an initial trainable implementation:

- semantic-state branch: temporal transformer over frame semantics
- dynamic-change branch: transformer over frame deltas
- fusion: learned gate over state and delta tokens
- loss: temporal smoothness plus state-delta alignment

This keeps the module replaceable while staying fully runnable.

### Abnormal prompts

Abnormal prompts are used only as text priors. No abnormal video, abnormal label, weak label, or pseudo abnormal data is used in training.

## 13. Known Limitations

- The default `base.yaml` uses a dummy CLIP backend so dry-runs work offline and without downloading model weights.
- The manifold module is a first-pass local reconstruction approximation.
- The event evolution module is a first-pass dual-branch implementation.
- Performance-oriented tuning for ShanghaiTech is intentionally not the priority here; engineering completeness and reproducibility come first.

## 14. Future Work

- Stronger manifold learning with explicit graph Laplacian optimization
- Better event evolution modeling with learned event tokens or temporal attention fusion
- Richer prompt engineering and prompt ensembling
- Better clip-to-frame score calibration and temporal smoothing

## 15. Minimal Server Workflow

After you upload ShanghaiTech to the server:

1. Generate train/test manifests.
2. Point config paths to those manifests.
3. Keep the training manifest normal-only.
4. Switch `model.clip.backend` to `open_clip` if you want the real CLIP encoder.
5. Train, evaluate, and infer with the commands above.
