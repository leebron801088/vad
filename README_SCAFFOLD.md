# README scaffold for Codex to complete

# Normal-Only Video Anomaly Detection with CLIP and Semantic Manifold Modeling

## 1. Introduction
This project implements a normal-only video anomaly detection framework on the ShanghaiTech dataset.

Training uses:
- only normal training videos
- normal text prompts
- optional abnormal text prompts as semantic priors only

Training does **not** use:
- abnormal videos
- abnormal labels
- weak supervision
- pseudo abnormal data
- skeleton/pose features

## 2. Method Overview
The framework includes:
- CLIP image encoder
- CLIP text encoder
- temporal transformer
- Top-K / Soft Top-K pseudo semantic assignment
- abnormal text semantic repulsion
- semantic manifold regularization
- event evolution temporal modeling

## 3. Repository Structure
Please explain the purpose of each main folder.

## 4. Environment Setup
Provide installation commands for:
- Python 3.10+
- pip install -r requirements.txt

## 5. Dataset Preparation
Explain:
- expected ShanghaiTech directory structure
- how to configure dataset path
- how train/test splits are loaded
- how frame-level labels are read at evaluation

## 6. Prompt Files
Explain:
- `data/prompts/normal_prompts.txt`
- `data/prompts/abnormal_prompts.txt`

## 7. Config Files
Explain main config fields:
- dataset
- model
- text prompts
- temporal module
- manifold module
- losses
- optimizer
- scheduler
- eval
- logging

## 8. Training
Provide the exact command.

## 9. Evaluation
Provide the exact command.

## 10. Inference
Provide the exact command.

## 11. Dry Run / Smoke Test
Provide commands for:
- tests
- train dry-run
- eval dry-run

## 12. Implementation Notes
Explain clearly:
- semantic manifold is currently an engineering approximation
- event evolution network is an initial implementation
- abnormal prompts are text-only priors
- training remains strictly normal-only

## 13. Known Limitations
List:
- current implementation prioritizes engineering completeness
- manifold and event evolution are first-pass implementations
- performance may need tuning

## 14. Future Work
List:
- stronger manifold learning
- better event evolution modeling
- better prompt engineering
- more robust temporal scoring
