# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Static and adaptive gradient clipping: `neurde/training/gradient_clipping.py`."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from hypothesis import given
from neurde.training.gradient_clipping import GradientClipping
from tests.support import strategies as st_k
from tests.support.assertions import present
from tests.support.externals import recording_tracker
from tests.support.training import clip_gradients, trainer_for

ADAPTIVE = (
    "gradient_clipping.enabled=true",
    "gradient_clipping.max_grad_norm=null",
    "gradient_clipping.alpha=0.5",
    "gradient_clipping.z_thresh=1.0",
    "gradient_clipping.warmup_steps=1",
    "gradient_clipping.mode=zscore",
    "gradient_clipping.clip_option=mean",
)


def _set_gradients(model: nn.Module, scale: float) -> float:
    """Give every parameter a gradient of *scale* and return the global norm it
    makes."""
    squares = 0.0
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, scale)
        squares += float(parameter.grad.pow(2).sum())
    return math.sqrt(squares)


def _norm(model: nn.Module) -> float:
    return math.sqrt(
        sum(
            float(p.grad.pow(2).sum()) for p in model.parameters() if p.grad is not None
        )
    )


@pytest.fixture(scope="module")
def static_clip_trainer(tmp_path_factory: pytest.TempPathFactory):
    return trainer_for(
        "testing/minimal", tmp_path=tmp_path_factory.mktemp("clip"), batch_size=1
    )


@pytest.mark.property
@given(scale=st_k.gradient_scales(), max_norm=st_k.gradient_scales())
def test_static_clipping_bounds_the_norm_and_reports_the_one_before(
    scale: float, max_norm: float, static_clip_trainer
) -> None:
    """Whatever the gradient, the norm after clipping is the smaller of its own and
    ``max_grad_norm``; the value returned is the norm before."""
    trainer, model = static_clip_trainer
    trainer.clipping = GradientClipping(
        trainer.clipping.config.model_copy(
            update={"enabled": False, "max_grad_norm": max_norm}
        ),
        process_config=trainer.process_config,
        logger=trainer.logger,
    )
    before = _set_gradients(model, scale)

    reported = clip_gradients(trainer, model)

    assert reported == pytest.approx(before, rel=1e-9)
    # torch's clip coefficient is max_norm / (norm + 1e-6): exact up to that epsilon
    assert _norm(model) == pytest.approx(min(before, max_norm), rel=1e-6, abs=2e-6)


def test_adaptive_clipping_leaves_a_steady_gradient_and_clips_a_spike(
    tmp_path: Path,
) -> None:
    trainer, model = trainer_for("testing/minimal", *ADAPTIVE, tmp_path=tmp_path)
    steady = _set_gradients(model, 1.0e-2)

    first = clip_gradients(trainer, model)
    initialized = present(trainer.clipping.clipper).initialized
    clipped_steady = _norm(model)
    spike = _set_gradients(model, 1.0)
    reported_spike = clip_gradients(trainer, model)

    assert first == pytest.approx(steady)
    assert initialized
    assert clipped_steady == pytest.approx(steady)
    assert reported_spike == pytest.approx(spike)
    assert _norm(model) < spike
    assert present(trainer.clipping.clipper).clips_per_log_interval == 1


def test_the_max_grad_norm_bounds_the_gradients_during_the_warmup_and_after(
    tmp_path: Path,
) -> None:
    trainer, model = trainer_for(
        "testing/minimal",
        *ADAPTIVE,
        "gradient_clipping.max_grad_norm=0.5",
        "gradient_clipping.warmup_steps=2",
        tmp_path=tmp_path,
    )
    clipper = trainer.clipping.clipper

    norms = []
    for _ in range(3):
        _set_gradients(model, 1.0)
        trainer.clipping.clip(model)
        norms.append((present(clipper).initialized, _norm(model)))

    assert [initialized for initialized, _ in norms] == [False, True, True]
    assert [norm for _, norm in norms] == pytest.approx([0.5] * 3, rel=1e-5)
    assert present(clipper).clips_per_log_interval == 3


def test_gradients_within_the_max_grad_norm_are_not_counted_as_clipped(
    tmp_path: Path,
) -> None:
    trainer, model = trainer_for(
        "testing/minimal",
        *ADAPTIVE,
        "gradient_clipping.max_grad_norm=100.0",
        "gradient_clipping.warmup_steps=5",
        tmp_path=tmp_path,
    )
    _set_gradients(model, 1.0e-2)

    clip_gradients(trainer, model)

    assert present(trainer.clipping.clipper).clips_per_log_interval == 0


def test_a_zero_gradient_does_not_count_toward_the_warmup(tmp_path: Path) -> None:
    trainer, model = trainer_for(
        "testing/minimal",
        *ADAPTIVE,
        "gradient_clipping.warmup_steps=2",
        tmp_path=tmp_path,
    )
    clipper = trainer.clipping.clipper

    for scale in (0.0, 1.0e-2, 0.0):
        _set_gradients(model, scale)
        clip_gradients(trainer, model)

    assert not present(clipper).initialized
    assert len(present(clipper).buffer) == 1


def test_a_non_finite_gradient_is_reported_untouched_and_feeds_no_statistics(
    tmp_path: Path,
) -> None:
    trainer, model = trainer_for("testing/minimal", *ADAPTIVE, tmp_path=tmp_path)
    clipper = trainer.clipping.clipper
    _set_gradients(model, 1.0e-2)
    clip_gradients(trainer, model)
    mean = present(clipper).mean
    parameter = next(iter(model.parameters()))
    assert parameter.grad is not None
    parameter.grad[...] = torch.nan
    others = [present(p.grad).clone() for p in list(model.parameters())[1:]]

    reported = clip_gradients(trainer, model)

    assert not math.isfinite(reported)
    assert present(clipper).mean == mean
    assert present(clipper).clips_per_log_interval == 0
    for kept, parameter in zip(others, list(model.parameters())[1:], strict=True):
        torch.testing.assert_close(parameter.grad, kept)


def test_adaptive_clipping_reports_under_the_gradient_clipping_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tracker = recording_tracker(monkeypatch)
    trainer, model = trainer_for(
        "testing/minimal",
        *ADAPTIVE,
        "runtime_logging.every_n=1",
        "task.train.loop.max_steps=3",
        tmp_path=tmp_path,
        tracker=tracker,
    )

    trainer.train(model=model)

    last = tracker.metrics[-1]
    assert "gradient_clipping/clip_count_per_log_interval" in last
    assert "gradient_clipping/ema_mean" in last
    assert "gradient_clipping/ema_std" in last
    assert not any(key.startswith("grad_clip_") for key in last)


@pytest.mark.parametrize(
    ("reset_on_curriculum", "reset_logged"),
    [
        pytest.param(True, True, id="reset"),
        pytest.param(False, False, id="kept"),
    ],
)
def test_a_curriculum_stage_change_resets_the_clipper_unless_told_not_to(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    reset_on_curriculum: bool,
    reset_logged: bool,
) -> None:
    caplog.set_level("INFO")
    trainer, model = trainer_for(
        "testing/minimal",
        *ADAPTIVE,
        f"gradient_clipping.reset_on_curriculum={str(reset_on_curriculum).lower()}",
        # A rate the untrained closure survives, so the second stage's rollout is finite.
        "task.train.optimizer.lr=1.0e-8",
        "task.train.loop.curriculum.pred_lengths=[1,2]",
        "task.train.loop.curriculum.N_epochs=[1,1]",
        task="train_solver",
        steps=40,
        tmp_path=tmp_path,
    )

    trainer.train(model=model)

    assert trainer.curriculum.pred_length == 2
    assert (
        "Reset adaptive gradient clipping statistics" in caplog.text
    ) is reset_logged
