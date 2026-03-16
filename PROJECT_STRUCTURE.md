# Suggested Project Structure

请按以下目录结构创建项目：

```text
vad_clip_normal_only/
├── AGENTS.md
├── README.md
├── requirements.txt
├── setup.py
├── configs/
│   ├── base.yaml
│   ├── shanghaitech_train.yaml
│   ├── shanghaitech_eval.yaml
│   ├── ablation_soft_topk.yaml
│   ├── ablation_manifold.yaml
│   └── ablation_event_evolution.yaml
├── data/
│   ├── prompts/
│   │   ├── normal_prompts.txt
│   │   └── abnormal_prompts.txt
│   └── splits/
│       └── README.md
├── scripts/
│   ├── train.sh
│   ├── eval.sh
│   ├── infer.sh
│   └── smoke_test.sh
├── tools/
│   ├── preprocess_shanghaitech.py
│   ├── cache_text_features.py
│   └── extract_clip_features.py
├── src/
│   └── vad/
│       ├── __init__.py
│       ├── registry.py
│       ├── utils/
│       │   ├── seed.py
│       │   ├── logger.py
│       │   ├── config.py
│       │   ├── metrics.py
│       │   ├── checkpoint.py
│       │   └── frame_score.py
│       ├── datasets/
│       │   ├── __init__.py
│       │   ├── shanghaitech.py
│       │   ├── video_loader.py
│       │   ├── transforms.py
│       │   └── prompt_loader.py
│       ├── models/
│       │   ├── __init__.py
│       │   ├── clip_backbone.py
│       │   ├── temporal_transformer.py
│       │   ├── event_evolution.py
│       │   ├── manifold.py
│       │   ├── scoring.py
│       │   └── vad_model.py
│       ├── losses/
│       │   ├── __init__.py
│       │   ├── contrastive.py
│       │   ├── soft_topk.py
│       │   ├── abnormal_repulsion.py
│       │   ├── manifold_loss.py
│       │   ├── temporal_consistency.py
│       │   └── build.py
│       ├── engine/
│       │   ├── trainer.py
│       │   ├── evaluator.py
│       │   └── inferencer.py
│       └── pipelines/
│           ├── train.py
│           ├── evaluate.py
│           └── infer.py
├── tests/
│   ├── test_dataset.py
│   ├── test_model_forward.py
│   ├── test_losses.py
│   ├── test_scoring.py
│   └── test_smoke_train_step.py
└── outputs/
    └── .gitkeep
```

---

## File responsibilities

### Root
- `AGENTS.md`: repository instructions for Codex
- `README.md`: setup, data prep, train/eval/infer docs
- `requirements.txt`: dependencies
- `setup.py`: optional package install support

### Configs
- `base.yaml`: common defaults
- `shanghaitech_train.yaml`: train config
- `shanghaitech_eval.yaml`: eval config
- `ablation_*.yaml`: feature toggles for ablations

### Data
- `normal_prompts.txt`: normal behavior prompts
- `abnormal_prompts.txt`: abnormal behavior prompts
- `splits/README.md`: expected split file format

### Scripts
- wrapper shell scripts for train/eval/infer/smoke test

### Tools
- optional preprocessing and caching utilities

### `src/vad/datasets`
- ShanghaiTech reading
- frame sequence slicing
- prompt loading
- raw frame or feature loading

### `src/vad/models`
- CLIP wrappers
- temporal transformer
- event evolution module
- semantic manifold utilities
- anomaly scoring
- main model

### `src/vad/losses`
- contrastive and manifold losses
- temporal evolution loss
- configurable loss builder

### `src/vad/engine`
- train loop
- eval loop
- inference loop

### `src/vad/pipelines`
- CLI entrypoints

### Tests
- import checks
- forward checks
- loss checks
- one-step training/eval dry-runs

---

## Required implementation notes

### Semantic manifold
Implement an initial, reasonable approximation using:
- text feature kNN graph
- weighted anchor reconstruction
- optional Laplacian regularization
- projection residual used both in training and inference

### Event evolution
Implement an initial dual-branch design:
- semantic state branch
- temporal delta branch
- gating or attention fusion
- consistency/evolution loss

### Scoring
Use a unified anomaly score such as:

```python
anomaly_score = alpha * (1 - normality_score) + beta * abnormal_similarity_score + gamma * manifold_residual
```

If event evolution deviation is implemented as an explicit score, make it configurable.

---

## Dry-run expectations

The repository must support:
- forward pass on dummy tensors
- one train step with mock data
- one eval step with mock labels
- CLI dry-run without full dataset
