# AGENTS.md

## Project goal
This repository implements normal-only video anomaly detection on ShanghaiTech using:
- CLIP visual/text encoders
- temporal transformer modeling
- Top-K / Soft Top-K semantic assignment
- abnormal text semantic repulsion
- semantic manifold regularization
- event evolution temporal modeling

Training must use only normal training videos from ShanghaiTech.

## Hard constraints
- Use only normal videos during training.
- Do not use abnormal videos, abnormal labels, weak labels, or pseudo-abnormal videos.
- Do not use skeleton / pose / keypoint features.
- Abnormal text prompts are allowed only as semantic prior, not as video supervision.
- Keep the code modular and runnable.
- The project must support direct execution with configs.

## Coding rules
- Use Python 3.10+
- Use PyTorch
- Add type hints to public functions
- Add docstrings to all non-trivial classes and functions
- Prefer readability over cleverness
- Avoid hidden global state
- Keep files focused and modular
- Avoid putting all logic into a single script

## Implementation rules
- All configurable values must go into YAML config files
- Dataset paths must never be hard-coded
- Text prompts must be loaded from text files
- Provide a minimal default config that can run on a small subset
- Provide smoke tests for:
  - import
  - forward
  - loss
  - one train step
  - one eval step

## Training assumptions
- Freeze CLIP backbone by default
- Train temporal modules and scoring heads by default
- Cache text features when possible
- Support both raw-frame loading and pre-extracted feature loading

## Required commands before finishing
Please run all of these before finalizing:

1. `python -m pytest tests -q`
2. `python -m src.vad.pipelines.train --config configs/base.yaml --dry-run`
3. `python -m src.vad.pipelines.evaluate --config configs/shanghaitech_eval.yaml --dry-run`

If any command fails, fix the code and rerun.

## Deliverables
The final result must include:
- full codebase
- README with setup and run commands
- example prompts
- working configs
- smoke tests
- notes on manifold approximation and event evolution initial implementation

## Important research note
This repository is an engineering implementation of the following research idea:
- normal-only training on ShanghaiTech
- no abnormal video access during training
- semantic alignment between normal videos and normal text
- optional abnormal text semantic prior
- semantic manifold and event evolution as extensible research modules

If a theory detail is underspecified, implement a reasonable, clearly documented approximation rather than skipping it.
