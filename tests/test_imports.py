"""Import smoke tests."""

from __future__ import annotations


def test_imports() -> None:
    from src.vad.datasets import ShanghaiTechDataset, SyntheticShanghaiTechDataset
    from src.vad.engine import Evaluator, Inferencer, Trainer
    from src.vad.losses import build_losses
    from src.vad.models import VideoAnomalyModel

    assert ShanghaiTechDataset is not None
    assert SyntheticShanghaiTechDataset is not None
    assert Trainer is not None
    assert Evaluator is not None
    assert Inferencer is not None
    assert build_losses is not None
    assert VideoAnomalyModel is not None
