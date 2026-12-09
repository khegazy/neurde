# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Learning-rate schedulers: `neurde/training/scheduler_factory.py` and the trainer's use of them."""

from __future__ import annotations

import pathlib

import pytest
import torch.nn as nn
import torch.optim as optim
from neurde.config.components.training import OptimizerConfig, SchedulerConfig
from neurde.training.scheduler_factory import build_scheduler
from tests.support import compose_case
from tests.support.cases import train_task
from tests.support.training import trainer_for

BASE_LR = 1.0e-3


def _optimizer() -> optim.AdamW:
    return optim.AdamW(nn.Linear(4, 3).parameters(), lr=BASE_LR)


def _build(
    optimizer: optim.Optimizer,
    scheduler: SchedulerConfig,
    *,
    n_epochs: int = 10,
    current_epoch: int = 0,
    current_step: int = 0,
):
    return build_scheduler(
        optimizer,
        scheduler,
        optimizer_config=OptimizerConfig(type="AdamW", lr=BASE_LR),
        n_epochs=n_epochs,
        steps_per_epoch=2,
        current_epoch=current_epoch,
        current_step=current_step,
    )


def test_fixed_warmup_is_step_stepped_and_reaches_base_lr() -> None:
    optimizer = _optimizer()
    scheduler = _build(optimizer, SchedulerConfig(type="fixed_warmup", warmup_steps=4))

    assert optimizer.param_groups[0]["lr"] == pytest.approx(2.5e-4)
    scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(5.0e-4)
    scheduler.step()
    scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(BASE_LR)


def test_fixed_warmup_requires_at_least_one_warmup_step() -> None:
    with pytest.raises(ValueError, match="warmup_steps >= 1"):
        _build(_optimizer(), SchedulerConfig(type="fixed_warmup", warmup_steps=0))


def test_cooldown_is_step_stepped_and_follows_a_sqrt_tail() -> None:
    optimizer = _optimizer()
    scheduler = _build(
        optimizer,
        SchedulerConfig.model_validate(
            {
                "type": "cooldown",
                "cooldown_fraction": 0.5,
                "cooldown_from_step": 2,
                "cooldown_to_step": 6,
            }
        ),
    )

    assert optimizer.param_groups[0]["lr"] == pytest.approx(BASE_LR)
    scheduler.step(4)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(BASE_LR)
    scheduler.step(5)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(
        BASE_LR * (1 - (1 / 2) ** 0.5)
    )
    scheduler.step(6)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0)


def test_cooldown_auto_starts_at_the_current_step() -> None:
    optimizer = _optimizer()
    scheduler = _build(
        optimizer,
        SchedulerConfig.model_validate(
            {
                "type": "cooldown",
                "cooldown_fraction": 0.5,
                "cooldown_from_step": "auto",
                "cooldown_to_step": "auto",
            }
        ),
        n_epochs=20,
        current_epoch=10,
        current_step=18,
    )

    scheduler.step(18)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(BASE_LR)
    scheduler.step(19)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(
        BASE_LR * (1 - (1 / 11) ** 0.5)
    )
    scheduler.step(29)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0)


def test_cooldown_epochs_turn_into_global_steps() -> None:
    """Two steps an epoch: epochs 1 to 3 are the steps 2 to 6, as in the step test above."""
    optimizer = _optimizer()
    scheduler = _build(
        optimizer,
        SchedulerConfig.model_validate(
            {
                "type": "cooldown",
                "cooldown_fraction": 0.5,
                "cooldown_from_epoch": 1,
                "cooldown_to_epoch": 3,
            }
        ),
    )

    scheduler.step(4)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(BASE_LR)
    scheduler.step(5)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(
        BASE_LR * (1 - (1 / 2) ** 0.5)
    )


@pytest.mark.parametrize(
    "scheduler",
    [
        pytest.param("OneCycleLR", id="onecycle"),
        pytest.param("REXScheduler", id="rex"),
        pytest.param("CosineAnnealingLR", id="cosine"),
        pytest.param("fixed_warmup", id="fixed-warmup"),
        pytest.param("cooldown", id="cooldown"),
    ],
)
def test_scheduler_max_lr_is_rejected_for_every_scheduler(scheduler: str) -> None:
    """The peak rate is ``optimizer.lr``; ``scheduler.max_lr`` is refused before the
    scheduler's own signature is consulted."""
    with pytest.raises(ValueError, match="scheduler.max_lr is not supported"):
        _build(
            _optimizer(),
            SchedulerConfig.model_validate(
                {"type": scheduler, "max_lr": BASE_LR, "total_steps": 10, "min_lr": 0.0}
            ),
        )


@pytest.mark.parametrize(
    ("override", "scheduler_name"),
    [
        pytest.param("scheduler=cosine_annealing", "CosineAnnealingLR", id="cosine"),
        pytest.param("scheduler=rex", "REXScheduler", id="rex"),
    ],
)
def test_composed_scheduler_presets_build(override: str, scheduler_name: str) -> None:
    run_cfg = compose_case("testing/minimal", [override], task="train_closure")
    optimizer = optim.AdamW(
        nn.Linear(4, 3).parameters(), lr=train_task(run_cfg).train.optimizer.lr
    )

    scheduler = build_scheduler(
        optimizer,
        train_task(run_cfg).train.scheduler,
        optimizer_config=train_task(run_cfg).train.optimizer,
        n_epochs=3,
        steps_per_epoch=2,
    )

    assert type(scheduler).__name__ == scheduler_name


def test_an_arbitrary_pytorch_optimizer_scheduler_is_built_by_type_name() -> None:
    optimizer = _optimizer()
    scheduler = _build(
        optimizer,
        SchedulerConfig.model_validate(
            {"type": "REXScheduler", "total_steps": 10, "min_lr": 1.0e-5}
        ),
    )

    assert type(scheduler).__name__ == "REXScheduler"
    assert scheduler.max_lr == pytest.approx(BASE_LR)


def test_trainer_steps_its_warmup_scheduler_per_batch(tmp_path: pathlib.Path) -> None:
    """A trainer on a step-wise warmup advances the schedule once per optimizer step, so
    after more steps than the warmup it sits at the base rate."""
    trainer, model = trainer_for(
        "testing/minimal",
        "scheduler.warmup_steps=2",
        "optimizer.lr=0.001",
        tmp_path=tmp_path,
    )

    trainer.train(model=model)

    assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(BASE_LR)
