# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The train loop: `neurde/training/train.py`.

How an epoch resumes and how a run ends, on real trainers over real tiny rollouts.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch
from neurde.utils import signal_handler
from tests.support.externals import recording_tracker
from tests.support.training import initialize_trainer, trainer_for

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel
    from neurde.data.sample import SupervisedSample
    from neurde.training.train import TrainerClass

# ---- resuming mid-epoch --------------------------------------------------------------


def test_a_mid_epoch_resume_runs_only_the_batches_left(tmp_path: Path) -> None:
    """Stopped after three of the epoch's twelve batches, a resumed trainer skips those
    three through the sampler offset and takes the other nine."""
    first, first_model = trainer_for(
        "testing/minimal",
        "runtime_logging.every_n=1",
        "task.train.loop.max_steps=3",
        tmp_path=tmp_path / "first",
    )
    first.train(model=first_model)
    saved = first.checkpoints.store.resume_path()
    assert saved is not None
    assert first.train_state.global_step == 3
    resumed, resumed_model = trainer_for(
        "testing/minimal",
        f"task.train.from_checkpoint={saved}",
        tmp_path=tmp_path / "second",
    )

    resumed.train(model=resumed_model)

    # the epoch has 12 batches: 3 before the stop, 9 after the resume
    assert resumed.train_state.global_step == 12


def test_a_non_finite_gradient_stops_the_run_with_an_error_naming_the_parameters(
    tmp_path: Path,
) -> None:
    """The run raises (an ``Exception``, so the app records a failed trial and exits
    non-zero) instead of exiting quietly with status 0."""
    trainer, model = trainer_for(
        "testing/minimal", task="train_closure", tmp_path=tmp_path
    )
    with torch.no_grad():
        next(model.parameters()).fill_(float("nan"))

    with pytest.raises(FloatingPointError, match="non-finite gradients in .*layers"):
        trainer.train(model)


# ---- what the curriculum is told -----------------------------------------------------


def test_the_curriculum_is_offered_a_validation_loss_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validation runs on the step cadence, not every epoch, so an epoch end with no new
    validation has no loss to offer: the last one repeated would count as a validation
    that failed to improve, and a stage's patience would run out on one number."""
    trainer, model = trainer_for(
        "testing/minimal", "runtime_logging.every_n=30", tmp_path=tmp_path
    )
    trainer.N_epochs = 5  # 12 batches an epoch: validation at step 30, in epoch 2
    offered: list[float | None] = []
    ended: list[int] = []
    on_epoch_end = trainer.curriculum.on_epoch_end

    def record(*, epoch: int, valid_loss: float | None, **kwargs: int) -> object:
        offered.append(valid_loss)
        ended.append(epoch)
        return on_epoch_end(epoch=epoch, valid_loss=valid_loss, **kwargs)

    monkeypatch.setattr(trainer.curriculum, "on_epoch_end", record)

    trainer.train(model)

    # an epoch end is offered after each epoch but the last: epochs 0 to 3 ended
    assert ended == [0, 1, 2, 3]
    assert [loss is not None for loss in offered] == [False, False, True, False]


# ---- the curriculum counts the epochs that ended ------------------------------------

TWO_STAGES = (
    "model=corbetta",
    "collision@case.collision=bgk/bgk",
    "task.train.loop.curriculum.type=explicit",
    "task.train.loop.curriculum.pred_lengths=[1,2]",
    "task.train.loop.curriculum.N_epochs=[2,1]",
)


def _horizon_of_each_epoch(trainer: TrainerClass) -> dict[int, int]:
    """The horizon that each epoch trains at, read at its first batch."""
    horizons: dict[int, int] = {}
    engine = trainer.grad_engine
    accumulate = engine.accumulate

    def record(
        model: DistributedNeurdeModel, sample: SupervisedSample, real: int | None = None
    ) -> float:
        horizons.setdefault(trainer.train_state.epoch, trainer.train_state.pred_length)
        return accumulate(model, sample, real=real)

    setattr(engine, "accumulate", record)  # noqa: B010
    return horizons


def test_the_first_stage_of_an_explicit_curriculum_runs_all_its_epochs(
    tmp_path: Path,
) -> None:
    """No epoch has ended before epoch 0, so the call that precedes it counts none: a
    stage of two epochs trains two before the horizon moves."""
    trainer, model = trainer_for(
        "testing/minimal_compressible",
        *TWO_STAGES,
        task="train_solver",
        steps=30,
        tmp_path=tmp_path,
    )
    horizons = _horizon_of_each_epoch(trainer)
    assert trainer.N_epochs == 3

    trainer.train(model=model)

    assert horizons == {0: 1, 1: 1, 2: 2}


@pytest.mark.parametrize("stop", [14, 17], ids=["epoch-boundary", "mid-epoch"])
def test_a_resumed_run_keeps_the_schedule_of_the_run_that_was_not_stopped(
    tmp_path: Path, stop: int
) -> None:
    """
    Epoch 0 has 14 batches.

    Stopped at the end of epoch 0, a resume counts that epoch when it starts epoch 1.
    Stopped in epoch 1, the curriculum in the checkpoint counted epoch 0 when epoch 1
    began, and the resume does not count it again.
    """
    first, first_model = trainer_for(
        "testing/minimal_compressible",
        *TWO_STAGES,
        "runtime_logging.every_n=1",
        f"task.train.loop.max_steps={stop}",
        task="train_solver",
        steps=30,
        tmp_path=tmp_path / "first",
    )
    first.train(model=first_model)
    saved = first.checkpoints.store.resume_path()
    assert saved is not None
    assert first.train_state.global_step == stop
    resumed, resumed_model = trainer_for(
        "testing/minimal_compressible",
        *TWO_STAGES,
        f"task.train.from_checkpoint={saved}",
        task="train_solver",
        steps=30,
        tmp_path=tmp_path / "second",
    )
    horizons = _horizon_of_each_epoch(resumed)

    resumed.train(model=resumed_model)

    assert horizons == {1: 1, 2: 2}  # epochs 1 and 2 of a run that was not stopped


# ---- shutdown ------------------------------------------------------------------------


@pytest.fixture
def no_shutdown() -> Iterator[None]:
    """Leave no shutdown request behind: the flag is one of the process."""
    signal_handler.clear_shutdown_request()
    yield
    signal_handler.clear_shutdown_request()


def _request_shutdown_at_forward(
    model: DistributedNeurdeModel, *, call: int, training: bool
) -> None:
    """
    Request a shutdown in the *call*-th forward pass of the model in that mode.

    The forward pass runs inside the step, or inside the validation, so the request
    arrives where a signal or the walltime would.
    """
    calls = 0

    def hook(module: torch.nn.Module, args: object, output: object) -> None:
        nonlocal calls
        if module.training is training:
            calls += 1
            if calls == call:
                signal_handler.request_shutdown()

    model.register_forward_hook(hook)


def _resumed(
    saved: Path, tmp_path: Path
) -> tuple[TrainerClass, DistributedNeurdeModel]:
    """
    A trainer that continues the run of *saved*.

    The request of the first run ends: a simulation that writes the data of the new
    trainer stops at once while one is pending.
    """
    signal_handler.clear_shutdown_request()
    return trainer_for(
        "testing/minimal",
        f"task.train.from_checkpoint={saved}",
        steps=30,
        tmp_path=tmp_path,
    )


@pytest.mark.usefixtures("no_shutdown")
@pytest.mark.parametrize(
    ("every_n", "reported"),
    [
        pytest.param(3, [0.0], id="the-step-is-a-cadence-step"),
        pytest.param(2, [0.0, 2.0], id="the-step-is-between-cadence-steps"),
    ],
)
def test_a_shutdown_request_during_a_step_ends_the_run_after_that_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    every_n: int,
    reported: list[float],
) -> None:
    """
    The run stops after the step that the request arrived in.

    It reports nothing at that step, whether the step is a cadence step or the closing
    cadence is owed there, and its checkpoint resumes the epoch where it stopped.
    """
    tracker = recording_tracker(monkeypatch)
    trainer, model = trainer_for(
        "testing/minimal",
        f"runtime_logging.every_n={every_n}",
        steps=30,
        tmp_path=tmp_path,
        tracker=tracker,
    )
    _request_shutdown_at_forward(model, call=3, training=True)

    summary = trainer.train(model=model)

    assert summary["interrupted"] is True
    assert len(trainer.train_loader) > 3
    assert trainer.train_state.global_step == 3
    # one sample for each step, so the reports are at the steps of the list
    assert [m["train/samples_seen"] for m in tracker.metrics] == reported
    saved = trainer.checkpoints.store.resume_path()
    assert saved is not None
    resumed, resumed_model = _resumed(saved, tmp_path / "resumed")
    resumed.train(model=resumed_model)
    # one epoch in the loop: the resumed run takes the steps that the epoch has left
    assert resumed.train_state.global_step == len(trainer.train_loader)


@pytest.mark.usefixtures("no_shutdown")
def test_a_shutdown_request_during_a_validation_ends_the_run_before_the_next_batch(
    tmp_path: Path,
) -> None:
    trainer, model = trainer_for(
        "testing/minimal", "runtime_logging.every_n=2", steps=30, tmp_path=tmp_path
    )
    _request_shutdown_at_forward(model, call=1, training=False)

    summary = trainer.train(model=model)

    assert summary["interrupted"] is True
    assert len(trainer.train_loader) > 2
    assert trainer.train_state.global_step == 2


@pytest.mark.usefixtures("no_shutdown")
def test_a_shutdown_request_in_the_validation_that_ends_an_epoch_resumes_in_the_next(
    tmp_path: Path,
) -> None:
    trainer, model = trainer_for(
        "testing/minimal", "runtime_logging.every_n=15", steps=30, tmp_path=tmp_path
    )
    last = len(trainer.train_loader)
    assert last == 15
    _request_shutdown_at_forward(model, call=1, training=False)

    summary = trainer.train(model=model)

    # the one epoch of the loop ended: nothing is left for a continuation job
    assert summary["interrupted"] is False
    assert trainer.train_state.global_step == last
    saved = trainer.checkpoints.store.resume_path()
    assert saved is not None
    resumed, resumed_model = _resumed(saved, tmp_path / "resumed")
    initialize_trainer(resumed, resumed_model)
    assert resumed.train_state.epoch == 1
    assert resumed.train_state.global_step == last


@pytest.mark.usefixtures("no_shutdown")
def test_a_run_that_starts_within_the_margin_makes_one_step(tmp_path: Path) -> None:
    """The first batch of an epoch runs whatever the request: a run makes progress."""
    trainer, model = trainer_for("testing/minimal", steps=30, tmp_path=tmp_path)
    signal_handler.request_shutdown()

    summary = trainer.train(model=model)

    assert summary["interrupted"] is True
    assert trainer.train_state.global_step == 1


@pytest.mark.usefixtures("no_shutdown")
def test_a_shutdown_request_at_the_end_of_an_epoch_that_is_not_the_last_leaves_epochs_to_run(
    tmp_path: Path,
) -> None:
    trainer, model = trainer_for(
        "testing/minimal",
        "++task.train.loop.epochs=2",
        "runtime_logging.every_n=15",
        steps=30,
        tmp_path=tmp_path,
    )
    assert (len(trainer.train_loader), trainer.N_epochs) == (15, 2)
    _request_shutdown_at_forward(model, call=1, training=False)

    summary = trainer.train(model=model)

    assert summary["interrupted"] is True
    assert trainer.train_state.global_step == 15


@pytest.mark.usefixtures("no_shutdown")
def test_a_training_that_no_one_stopped_is_not_interrupted(tmp_path: Path) -> None:
    trainer, model = trainer_for("testing/minimal", steps=30, tmp_path=tmp_path)

    summary = trainer.train(model=model)

    assert summary["interrupted"] is False
