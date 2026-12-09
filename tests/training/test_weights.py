# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The weights a run starts from: ``weights.<component>=<checkpoint or run>``.

`resolve_weights_ref` names the file a reference means; a run loads it into the
component the name says, and a checkpoint that was written by another component is
refused. Every load builds the real trainer's model.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch
from neurde.checkpoints.files import resolve_weights_ref
from neurde.checkpoints.interface import INTERFACE_KEY, CheckpointInterfaceError
from neurde.simulation.access import checkpoints_of, solver_of
from neurde.solver.lbm.solver import LBMSolver
from tests.support.assertions import present
from tests.support.training import initialize_trainer, trainer_for

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel


def _lbm(model: DistributedNeurdeModel) -> LBMSolver:
    solver = solver_of(model)
    assert isinstance(solver, LBMSolver)
    return solver


def _touch(path: Path, stamp: int = 1) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    os.utime(path, (stamp, stamp))
    return path


# ---- what a reference means --------------------------------------------------------


def test_a_file_is_the_weights_it_names(tmp_path: Path) -> None:
    weights = _touch(tmp_path / "any-name.pt")

    assert resolve_weights_ref(weights, "G") == weights


def test_a_run_is_its_newest_optimal_checkpoint(tmp_path: Path) -> None:
    _touch(tmp_path / "checkpoints" / "_save-optimal_step-3.pt")
    newest = _touch(tmp_path / "checkpoints" / "_save-optimal_step-12.pt")
    _touch(tmp_path / "checkpoints" / "_save-latest_step-99.pt")

    assert resolve_weights_ref(tmp_path, "solver") == newest


def test_a_solver_run_keeps_each_component_in_its_own_directory(
    tmp_path: Path,
) -> None:
    """
    The solver's file sits in ``checkpoints/``, beside ``G/`` and ``stabilizer/``:

    a name takes its own directory, not whichever file is newest.
    """
    _touch(tmp_path / "checkpoints" / "_save-optimal_step-9.pt")
    closure = _touch(tmp_path / "checkpoints" / "G" / "_save-optimal_step-4.pt")
    stabilizer = _touch(
        tmp_path / "checkpoints" / "stabilizer" / "_save-optimal_step-2.pt"
    )

    assert resolve_weights_ref(tmp_path, "G") == closure
    assert resolve_weights_ref(tmp_path / "checkpoints", "stabilizer") == stabilizer


def test_a_reference_that_holds_no_optimal_checkpoint_says_where_it_looked(
    tmp_path: Path,
) -> None:
    _touch(tmp_path / "checkpoints" / "_save-latest_step-1.pt")

    with pytest.raises(
        FileNotFoundError, match=r"weights\.G: .*looked in .*checkpoints"
    ):
        resolve_weights_ref(tmp_path, "G")


# ---- what a run does with them -----------------------------------------------------


def _saved_closure(tmp_path: Path) -> tuple[DistributedNeurdeModel, Path]:
    """A trained-and-saved ``F`` closure and the run directory it left."""
    _, model = trainer_for("testing/minimal", tmp_path=tmp_path)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.25)
    checkpoints_of(model).save(1, is_optimal=True)
    return model, tmp_path / "run"


def test_a_closure_run_starts_from_the_run_it_is_pointed_at(tmp_path: Path) -> None:
    saved, run = _saved_closure(tmp_path / "saved")

    trainer, model = trainer_for(
        "testing/minimal", f"weights.F={run}", tmp_path=tmp_path / "fresh"
    )
    initialize_trainer(trainer, model)

    for name, value in saved.state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], value)


def test_a_solver_run_takes_a_closures_weights_from_the_run_that_trained_it(
    tmp_path: Path,
) -> None:
    saved, run = _saved_closure(tmp_path / "saved")

    trainer, model = trainer_for(
        "testing/minimal",
        f"weights.F={run}",
        task="train_solver",
        tmp_path=tmp_path / "solver",
    )
    initialize_trainer(trainer, model)

    equilibrium = _lbm(model).equilibria["F"]
    for name, value in saved.state_dict().items():
        torch.testing.assert_close(equilibrium.state_dict()[name], value)


def test_an_eval_that_names_only_a_component_loads_it_without_a_solver_checkpoint(
    tmp_path: Path,
) -> None:
    """What `eval_solver weights.F=<run>` does: no solver file is expected."""
    saved, run = _saved_closure(tmp_path / "saved")
    _, model = trainer_for(
        "testing/minimal",
        f"weights.F={run}",
        task="train_solver",
        tmp_path=tmp_path / "solver",
    )

    checkpoints_of(model).load_optimal(expect_checkpoint=False)

    equilibrium = _lbm(model).equilibria["F"]
    for name, value in saved.state_dict().items():
        torch.testing.assert_close(equilibrium.state_dict()[name], value)


@pytest.mark.parametrize("by", ["training", "eval"])
def test_a_solver_run_takes_its_stabilizer_model_from_the_run_that_trained_it(
    tmp_path: Path, by: str
) -> None:
    """A training run loads it when it starts; an eval loads it with no solver file to
    read (`eval_solver weights.stabilizer=<run>`)."""
    _, trained = trainer_for(
        "testing/minimal_stabilizer",
        task="train_collision",
        tmp_path=tmp_path / "stabilizer",
    )
    with torch.no_grad():
        for parameter in trained.parameters():
            parameter.add_(0.25)
    checkpoints_of(trained).save(1, is_optimal=True)

    trainer, model = trainer_for(
        "testing/minimal_stabilizer",
        "model=stabilizer_mlp",
        f"weights.stabilizer={tmp_path / 'stabilizer' / 'run'}",
        task="train_solver",
        tmp_path=tmp_path / "solver",
    )
    if by == "training":
        initialize_trainer(trainer, model)
    else:
        checkpoints_of(model).load_optimal(expect_checkpoint=False)

    for name, value in trained.state_dict().items():
        torch.testing.assert_close(
            present(present(_lbm(model).collision).stabilizer).state_dict()[name], value
        )


def test_weights_of_another_component_are_refused_by_name(tmp_path: Path) -> None:
    """A checkpoint of the closure ``G`` is not the weights of ``F``, whatever its
    widths: the run's directory may hold either."""
    _, run = _saved_closure(tmp_path / "saved")
    path = next((run / "checkpoints").glob("_save-optimal_step-*.pt"))
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload[INTERFACE_KEY]["component"] = "G"
    torch.save(payload, path)

    trainer, model = trainer_for(
        "testing/minimal", f"weights.F={path}", tmp_path=tmp_path / "fresh"
    )

    with pytest.raises(
        CheckpointInterfaceError, match="component: checkpoint 'G', this run 'F'"
    ):
        initialize_trainer(trainer, model)


def test_loading_one_file_into_a_solver_leaves_its_components_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`load_path` is the start from named weights: the solver file only, because
    `load_optimal` would also demand the optimal file of every component."""
    _, saved = trainer_for(
        "testing/minimal", task="train_solver", tmp_path=tmp_path / "saved"
    )
    checkpoints_of(saved).save(1, is_optimal=True)
    file = next((tmp_path / "saved" / "run" / "checkpoints").glob("_save-optimal_*.pt"))
    _, model = trainer_for(
        "testing/minimal", task="train_solver", tmp_path=tmp_path / "fresh"
    )

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("a component was loaded")

    for component in _lbm(model).learned_components().values():
        monkeypatch.setattr(component.checkpoints, "load_optimal", refuse)

    assert checkpoints_of(model).load_path(file) is not None
