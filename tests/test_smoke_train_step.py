"""Train/eval smoke tests."""

from __future__ import annotations

from pathlib import Path

from src.vad.datasets import build_dataloaders
from src.vad.engine import Evaluator, Trainer
from src.vad.models import build_model
from src.vad.utils import load_checkpoint


def test_one_train_and_eval_step(base_config: dict, prompt_lists: tuple[list[str], list[str]]) -> None:
    normal_prompts, abnormal_prompts = prompt_lists
    model = build_model(base_config, normal_prompts=normal_prompts, abnormal_prompts=abnormal_prompts)
    train_loader, eval_loader = build_dataloaders(base_config, dry_run=True)

    class _Logger:
        def info(self, *_args, **_kwargs) -> None:
            return None

    logger = _Logger()
    evaluator = Evaluator(model=model, device=model.device, logger=logger)
    trainer = Trainer(model=model, config=base_config, device=model.device, logger=logger)
    metrics = trainer.fit(train_loader, eval_loader=eval_loader, evaluator=evaluator, dry_run=True)

    assert "loss_total" in metrics or "frame_auc" in metrics
    checkpoint = Path(base_config["output_dir"]) / "checkpoints" / "best.pt"
    assert checkpoint.exists()


def test_resume_train_step(base_config: dict, prompt_lists: tuple[list[str], list[str]]) -> None:
    normal_prompts, abnormal_prompts = prompt_lists
    train_loader, eval_loader = build_dataloaders(base_config, dry_run=True)

    class _Logger:
        def info(self, *_args, **_kwargs) -> None:
            return None

    logger = _Logger()
    model = build_model(base_config, normal_prompts=normal_prompts, abnormal_prompts=abnormal_prompts)
    trainer = Trainer(model=model, config=base_config, device=model.device, logger=logger)
    evaluator = Evaluator(model=model, device=model.device, logger=logger)
    trainer.fit(train_loader, eval_loader=eval_loader, evaluator=evaluator, dry_run=False)

    last_checkpoint_path = Path(base_config["output_dir"]) / "checkpoints" / "last.pt"
    assert last_checkpoint_path.exists()
    first_checkpoint = load_checkpoint(last_checkpoint_path)
    assert int(first_checkpoint["epoch"]) == int(base_config["training"]["epochs"])

    base_config["training"]["epochs"] = int(base_config["training"]["epochs"]) + 1
    resumed_model = build_model(base_config, normal_prompts=normal_prompts, abnormal_prompts=abnormal_prompts)
    resumed_trainer = Trainer(model=resumed_model, config=base_config, device=resumed_model.device, logger=logger)
    resumed_evaluator = Evaluator(model=resumed_model, device=resumed_model.device, logger=logger)
    resumed_trainer.fit(
        train_loader,
        eval_loader=eval_loader,
        evaluator=resumed_evaluator,
        dry_run=False,
        resume_path=last_checkpoint_path,
    )

    resumed_checkpoint = load_checkpoint(last_checkpoint_path)
    assert int(resumed_checkpoint["epoch"]) == int(base_config["training"]["epochs"])
