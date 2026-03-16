"""Evaluation metrics."""

from __future__ import annotations

from typing import Iterable

import numpy as np


def frame_level_auc(labels: Iterable[float], scores: Iterable[float]) -> float:
    """Compute frame-level ROC AUC without requiring scikit-learn at runtime."""

    labels_array = np.asarray(list(labels), dtype=np.float32)
    scores_array = np.asarray(list(scores), dtype=np.float32)
    if labels_array.size == 0 or np.unique(labels_array).size < 2:
        return float("nan")

    positive = labels_array > 0.5
    negative = ~positive
    pos_scores = scores_array[positive]
    neg_scores = scores_array[negative]
    comparisons = (pos_scores[:, None] > neg_scores[None, :]).mean()
    ties = 0.5 * (pos_scores[:, None] == neg_scores[None, :]).mean()
    return float(comparisons + ties)
