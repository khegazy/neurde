# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Saving and resuming a training run: `neurde/training/trainer_checkpoints.py and `TrainerClass` resume`.

Every row trains a real trainer for a few steps, so what is on disk is what a run
leaves, and resumes a second real trainer from it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
from neurde.logging.experiment import LoggerClass
from neurde.training.train import TrainerClass
from tests.support.assertions import narrow, present
from tests.support.externals import recording_tracker
from tests.support.training import initialize_trainer, trainer_for

EVERY_STEP = ("runtime_logging.every_n=1", "task.train.loop.max_steps=3")
CLIPPING = (
    "gradient_clipping.enabled=true",
    "gradient_clipping.max_grad_norm=null",
    "gradient_clipping.warmup_steps=1",
)


@dataclass(frozen=True)
class SavedRun:
    trainer: TrainerClass
    model: torch.nn.Module
    checkpoint: Path
    directory: Path


@pytest.fixture(scope="module")
def saved(tmp_path_factory: pytest.TempPathFactory) -> SavedRun:
    """A learned closure run stopped after 3 of its 12 batches, with a checkpoint at each
    step."""
    directory = tmp_path_factory.mktemp("saved")
    trainer, model = trainer_for(
        "testing/minimal",
        *EVERY_STEP,
        *CLIPPING,
        tmp_path=directory,
    )
    trainer.train(model=model)
    checkpoint = trainer.checkpoints.store.resume_path()
    assert checkpoint is not None
    return SavedRun(trainer, model, checkpoint, directory)


def _resumed(
    saved: SavedRun, tmp_path: Path, *overrides: str, from_checkpoint: bool = True
):
    """A second trainer, resumed from *saved* and stopped before its first epoch."""
    trainer, model = trainer_for(
        "testing/minimal",
        *(
            [f"task.train.from_checkpoint={saved.checkpoint}"]
            if from_checkpoint
            else []
        ),
        *CLIPPING,
        *overrides,
        tmp_path=tmp_path,
    )
    initialize_trainer(trainer, model)
    return trainer, model


# ---- what a checkpoint holds -------------------------------------------------------


def test_a_training_checkpoint_holds_weights_optimizer_and_scheduler(
    saved: SavedRun,
) -> None:
    payload = torch.load(saved.checkpoint, map_location="cpu", weights_only=False)

    assert {"model", "optimizer", "lr_scheduler"} <= set(payload)
    assert payload["global_step"] == 3


def test_a_checkpoint_carries_the_gradient_clipper_state(saved: SavedRun) -> None:
    payload = torch.load(saved.checkpoint, map_location="cpu", weights_only=False)

    assert payload["gradient_clipper_state"]["warmup_steps"] == 1


def test_a_run_with_milestone_steps_leaves_a_full_checkpoint_at_each(
    tmp_path: Path,
) -> None:
    trainer, model = trainer_for(
        "testing/minimal",
        "task.train.loop.save_milestone_steps=[2]",
        "task.train.loop.max_steps=3",
        tmp_path=tmp_path,
    )

    trainer.train(model=model)

    payload = torch.load(
        trainer.checkpoints.store.directory / "_save-milestone_step-2.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert {"model", "optimizer", "lr_scheduler"} <= set(payload)
    assert payload["global_step"] == 2
    assert "epoch_completed" in payload


def test_the_periodic_save_leaves_no_milestone(tmp_path: Path) -> None:
    trainer, model = trainer_for(
        "testing/minimal",
        *EVERY_STEP,
        tmp_path=tmp_path,
    )

    trainer.train(model=model)

    directory = trainer.checkpoints.store.directory
    assert list(directory.glob("*_save-latest_step-*.pt"))
    assert not list(directory.glob("*_save-milestone_step-*.pt"))


# ---- the save -> load round trip ---------------------------------------------------


def test_a_resume_restores_the_step_counters(saved: SavedRun, tmp_path: Path) -> None:
    resumed, _ = _resumed(saved, tmp_path)

    assert resumed.train_state.global_step == 3
    assert resumed.train_state.intra_epoch_step == 3
    assert resumed.train_state.epoch == 0


@pytest.mark.parametrize(
    "field",
    ["forward_mem_unit", "max_grad_evals", "accum_batch_size", "n_accum_steps"],
)
def test_a_resume_restores_the_memory_plan(
    saved: SavedRun, tmp_path: Path, field: str
) -> None:
    resumed, _ = _resumed(saved, tmp_path)

    assert getattr(resumed.accumulation, field) == getattr(
        saved.trainer.accumulation, field
    )


def test_a_resume_restores_the_weights(saved: SavedRun, tmp_path: Path) -> None:
    resumed, model = _resumed(saved, tmp_path)

    for name, value in saved.model.state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], value)


def test_a_resume_restores_the_rng_state(saved: SavedRun, tmp_path: Path) -> None:
    payload = torch.load(saved.checkpoint, map_location="cpu", weights_only=False)

    _resumed(saved, tmp_path)

    assert torch.equal(torch.get_rng_state(), payload["rng_state"]["torch"])


def test_a_resume_keeps_the_gradient_clipper_state_it_saved(
    saved: SavedRun, tmp_path: Path
) -> None:
    resumed, _ = _resumed(saved, tmp_path)

    assert (
        present(resumed.clipping.clipper).initialized
        == present(saved.trainer.clipping.clipper).initialized
    )
    assert present(resumed.clipping.clipper).mean == pytest.approx(
        present(saved.trainer.clipping.clipper).mean
    )


def test_a_resume_can_start_the_gradient_clipper_afresh(
    saved: SavedRun, tmp_path: Path
) -> None:
    resumed, _ = _resumed(saved, tmp_path, "task.train.resume_gradient_clipper=false")

    assert not resumed.clipping.clipper.initialized
    assert torch.isnan(torch.tensor(resumed.clipping.clipper.mean))


def test_a_resume_continues_the_flop_count_it_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resuming at step 3 and training to step 4 reports the FLOPs of four steps, not
    one: the cumulative count carries over."""
    tracker = recording_tracker(monkeypatch)
    first, first_model = trainer_for(
        "testing/minimal", *EVERY_STEP, tmp_path=tmp_path / "first", tracker=tracker
    )
    first.train(model=first_model)
    at_three = tracker.metrics[-1]["flops/cumulative_train_step"]
    checkpoint = present(first.checkpoints.store.resume_path())
    tracker.metrics.clear()
    second, second_model = trainer_for(
        "testing/minimal",
        "runtime_logging.every_n=1",
        "task.train.loop.max_steps=4",
        f"task.train.from_checkpoint={checkpoint}",
        tmp_path=tmp_path / "second",
        tracker=tracker,
    )

    second.train(model=second_model)

    at_four = tracker.metrics[-1]["flops/cumulative_train_step"]
    assert at_four == pytest.approx(at_three * 4 / 3)


# ---- where the epoch resumes ------------------------------------------------------


def test_a_resume_after_a_finished_epoch_starts_the_next_one(tmp_path: Path) -> None:
    """A checkpoint of a completed epoch has no half-finished epoch to resume: the cursor
    moves to the start of the next."""
    first, first_model = trainer_for(
        "testing/minimal",
        "runtime_logging.every_n=1",
        "task.train.loop.epochs=1",
        tmp_path=tmp_path / "first",
    )
    first.train(model=first_model)
    checkpoint = present(first.checkpoints.store.resume_path())
    second, second_model = trainer_for(
        "testing/minimal",
        f"task.train.from_checkpoint={checkpoint}",
        tmp_path=tmp_path / "second",
    )

    initialize_trainer(second, second_model)

    assert second.train_state.epoch == 1
    assert second.train_state.intra_epoch_step == 0


def test_a_resume_mid_epoch_skips_the_batches_already_taken(
    saved: SavedRun, tmp_path: Path
) -> None:
    """Three of twelve batches were taken: the resumed loader serves the rest through the
    sampler's start offset."""
    resumed, _ = _resumed(saved, tmp_path)

    assert (
        resumed.train_loader.sampler.start_offset == 3 * resumed.train_loader.batch_size
    )


# ---- no checkpoint, a pretrained model ---------------------------------------------


def test_a_fresh_run_without_a_checkpoint_keeps_its_defaults(tmp_path: Path) -> None:
    trainer, model = trainer_for("testing/minimal", tmp_path=tmp_path)

    initialize_trainer(trainer, model)

    assert trainer.train_state.global_step == 0
    assert trainer.train_state.epoch == 0
    assert trainer.train_state.intra_epoch_step == 0


def test_a_fresh_run_starts_from_the_pretrained_weights(
    saved: SavedRun, tmp_path: Path
) -> None:
    pretrained = tmp_path / "pretrained.pt"
    torch.save({"model": saved.model.state_dict()}, pretrained)

    trainer, model = trainer_for(
        "testing/minimal",
        f"weights.F={pretrained}",
        tmp_path=tmp_path / "run",
    )
    initialize_trainer(trainer, model)

    assert trainer.train_state.global_step == 0
    for name, value in saved.model.state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], value)


def _solver_bundle(tmp_path: Path) -> tuple[Any, Path]:
    """A trained solver run and the trainer bundle it left."""
    source, source_model = trainer_for(
        "testing/minimal",
        *EVERY_STEP,
        task="train_solver",
        tmp_path=tmp_path,
    )
    source.train(model=source_model)
    bundle = source.checkpoints.store.resume_path()
    assert bundle is not None
    return source_model, bundle


def test_a_fresh_solver_run_starts_from_the_weights_of_a_trainer_checkpoint(
    tmp_path: Path,
) -> None:
    """
    A bundle of a solver run, named as ``weights.solver``, gives its weights.

    The optimizer, the scheduler and the step counters stay fresh.
    """
    source_model, bundle = _solver_bundle(tmp_path / "source")
    trainer, model = trainer_for(
        "testing/minimal",
        f"weights.solver={bundle}",
        task="train_solver",
        tmp_path=tmp_path / "run",
    )
    initialize_trainer(trainer, model)

    assert trainer.train_state.global_step == 0
    for name, value in source_model.state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], value)


def test_a_bundle_of_another_component_is_refused_as_the_weights_of_a_closure(
    tmp_path: Path,
) -> None:
    """
    The solver's bundle holds the keys of the solver, and a closure matches none of them.

    A run that names the bundle as ``weights.F`` raises when it starts.
    """
    _, bundle = _solver_bundle(tmp_path / "source")
    trainer, model = trainer_for(
        "testing/minimal",
        f"weights.F={bundle}",
        task="train_solver",
        tmp_path=tmp_path / "run",
    )

    with pytest.raises(ValueError, match=r"holds no weight of this model"):
        initialize_trainer(trainer, model)


# ---- weights come from the newest checkpoint that has them ----------------------------


def test_a_resume_takes_weights_from_the_newest_save_that_has_them(
    tmp_path: Path,
) -> None:
    first, first_model = trainer_for(
        "testing/minimal",
        "task.train.loop.save_milestone_steps=[2,3]",
        "task.train.loop.max_steps=3",
        "runtime_logging.every_n=1",
        tmp_path=tmp_path,
    )
    first.train(model=first_model)
    directory = first.checkpoints.store.directory
    milestone = torch.load(
        directory / "_save-milestone_step-3.pt", map_location="cpu", weights_only=False
    )
    trainer_only = {k: v for k, v in milestone.items() if k != "model"}
    torch.save(trainer_only, directory / "_save-latest_step-9.pt")

    second, second_model = trainer_for(
        "testing/minimal",
        f"paths.run_dir={first.checkpoints.store.directory.parents[1]}",
        tmp_path=tmp_path / "second",
    )
    initialize_trainer(second, second_model)

    for name, value in milestone["model"].items():
        torch.testing.assert_close(second_model.state_dict()[name], value)
    assert second.train_state.global_step == 3


# ---- a solver's curriculum -----------------------------------------------------------

SOLVER_CURRICULUM = (
    "task.train.loop.curriculum.pred_lengths=[1,2]",
    "task.train.loop.curriculum.N_epochs=[1,1]",
    "optimizer.lr=1.0e-6",
)
"""
A step size that leaves the untrained solver where it started: with the preset's, its
populations have left the physical range by the second stage (their sum is negative), and
the checkpoint under test would be that of a run that is already garbage.
"""


def _solver_checkpoint(tmp_path: Path) -> tuple[TrainerClass, Path]:
    trainer, model = trainer_for(
        "testing/minimal",
        "runtime_logging.every_n=1",
        *SOLVER_CURRICULUM,
        task="train_solver",
        steps=40,
        tmp_path=tmp_path,
    )
    trainer.train(model=model)
    path = trainer.checkpoints.store.resume_path()
    assert path is not None
    return trainer, path


def test_a_resume_restores_the_curriculum_stage(tmp_path: Path) -> None:
    first, checkpoint = _solver_checkpoint(tmp_path / "first")
    second, second_model = trainer_for(
        "testing/minimal",
        *SOLVER_CURRICULUM,
        f"task.train.from_checkpoint={checkpoint}",
        task="train_solver",
        steps=40,
        tmp_path=tmp_path / "second",
    )

    initialize_trainer(second, second_model)

    assert first.curriculum.pred_length == 2
    assert second.curriculum.pred_length == 2
    assert second.train_state.pred_length == 2


def test_a_checkpoint_from_before_curricula_keeps_the_configured_stage(
    tmp_path: Path,
) -> None:
    _, checkpoint = _solver_checkpoint(tmp_path / "first")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    del payload["curriculum_state"]
    older = tmp_path / "older.pt"
    torch.save(payload, older)
    second, second_model = trainer_for(
        "testing/minimal",
        *SOLVER_CURRICULUM,
        f"task.train.from_checkpoint={older}",
        task="train_solver",
        steps=40,
        tmp_path=tmp_path / "second",
    )

    initialize_trainer(second, second_model)

    assert second.curriculum.pred_length == 1


# ---- the scheduler on resume ---------------------------------------------------------


def test_a_resume_rebuilds_a_warmup_scheduler_that_disagrees_with_the_step(
    tmp_path: Path,
) -> None:
    """Warmup state that lags the global step (a corrupted save) is rebuilt at the step,
    so the learning rate does not restart its warmup."""
    first, first_model = trainer_for(
        "testing/minimal",
        *EVERY_STEP,
        "scheduler.warmup_steps=2",
        "optimizer.lr=0.001",
        tmp_path=tmp_path / "first",
    )
    first.train(model=first_model)
    checkpoint = present(first.checkpoints.store.resume_path())
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    payload["lr_scheduler"]["last_epoch"] = 0
    lagging = tmp_path / "lagging.pt"
    torch.save(payload, lagging)

    second, second_model = trainer_for(
        "testing/minimal",
        "scheduler.warmup_steps=2",
        "optimizer.lr=0.001",
        f"task.train.from_checkpoint={lagging}",
        tmp_path=tmp_path / "second",
    )
    initialize_trainer(second, second_model)

    assert present(second.scheduler).last_epoch >= 2
    assert second.optimizer.param_groups[0]["lr"] == pytest.approx(1.0e-3)


def test_a_branch_run_builds_its_own_cooldown_scheduler_at_the_resumed_step(
    tmp_path: Path,
) -> None:
    """A warmup scheduler's state is not loaded into a cooldown one: the branch gets a
    cooldown that starts at the resumed step, still at the base rate."""
    first, first_model = trainer_for(
        "testing/minimal",
        *EVERY_STEP,
        "scheduler.warmup_steps=2",
        "optimizer.lr=0.001",
        tmp_path=tmp_path / "first",
    )
    first.train(model=first_model)
    checkpoint = present(first.checkpoints.store.resume_path())

    second, second_model = trainer_for(
        "testing/minimal",
        "scheduler=cooldown",
        "scheduler.cooldown_fraction=0.5",
        "scheduler.cooldown_from_step=3",
        "scheduler.cooldown_to_step=40",
        "optimizer.lr=0.001",
        f"task.train.from_checkpoint={checkpoint}",
        "task.train.resume_scheduler=false",
        tmp_path=tmp_path / "second",
    )
    initialize_trainer(second, second_model)

    assert second.train_state.global_step == 3
    assert second.optimizer.param_groups[0]["lr"] == pytest.approx(1.0e-3)


# ---- the tracker on resume ---------------------------------------------------------


@pytest.mark.parametrize("resume_tracker", [True, False])
def test_a_branch_run_reuses_the_tracker_run_only_when_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resume_tracker: bool
) -> None:
    tracker = recording_tracker(monkeypatch)
    first, first_model = trainer_for(
        "testing/minimal", *EVERY_STEP, tmp_path=tmp_path / "first", tracker=tracker
    )
    narrow(first.logger, LoggerClass).wandb_id = "old-wandb"
    first.train(model=first_model)
    checkpoint = present(first.checkpoints.store.resume_path())

    second, second_model = trainer_for(
        "testing/minimal",
        f"task.train.from_checkpoint={checkpoint}",
        f"task.train.resume_tracker={str(resume_tracker).lower()}",
        "task.train.resume_scheduler=false",
        tmp_path=tmp_path / "second",
        tracker=tracker,
    )
    initialize_trainer(second, second_model)

    assert (
        narrow(second.logger, LoggerClass).wandb_id == "old-wandb"
    ) is resume_tracker
