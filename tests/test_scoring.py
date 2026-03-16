"""Scoring smoke tests."""

from __future__ import annotations

import torch

from src.vad.models.scoring import (
    abnormal_similarity_score,
    normality_score,
    pairwise_cosine_similarity,
    soft_topk_assignment,
    topk_assignment,
    unified_anomaly_score,
)


def test_scoring_functions() -> None:
    video = torch.randn(3, 8)
    text = torch.randn(5, 8)
    similarity = pairwise_cosine_similarity(video, text)
    hard = topk_assignment(similarity, k=2)
    soft = soft_topk_assignment(similarity, k=2, temperature=0.07)
    normal = normality_score(similarity, soft)
    abnormal = abnormal_similarity_score(similarity, k=1)
    anomaly = unified_anomaly_score(normal, abnormal, torch.ones_like(normal) * 0.1, torch.zeros_like(normal), 1, 1, 1, 0)

    assert similarity.shape == (3, 5)
    assert hard.shape == similarity.shape
    assert soft.shape == similarity.shape
    assert normal.shape == (3,)
    assert anomaly.shape == (3,)
