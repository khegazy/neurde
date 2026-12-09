# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
``weights``: where a run's learned components start from, checked where it is composed.

An entry is a checkpoint file or a training run; compose names it by the file it holds,
and a name must be a learned component the task builds.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.support.cases import compose_case


def _checkpoint(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return path


def test_a_run_is_recorded_as_the_checkpoint_file_it_holds(tmp_path: Path) -> None:
    """The stored config names the file used, not the directory it was pointed at."""
    newest = _checkpoint(tmp_path / "checkpoints" / "_save-optimal_step-5.pt")
    _checkpoint(tmp_path / "checkpoints" / "_save-optimal_step-2.pt")

    run_cfg = compose_case(
        "testing/minimal", [f"weights.F={tmp_path}"], task="train_closure"
    )

    assert run_cfg.weights == {"F": newest.resolve()}


def test_a_solver_run_takes_its_closure_and_its_whole_solver(
    tmp_path: Path,
) -> None:
    closure = _checkpoint(tmp_path / "closure.pt")
    solver = _checkpoint(tmp_path / "solver.pt")

    run_cfg = compose_case(
        "testing/minimal",
        [f"weights.F={closure}", f"weights.solver={solver}"],
        task="train_solver",
    )

    assert set(run_cfg.weights) == {"F", "solver"}


@pytest.mark.parametrize(
    ("task", "overrides", "name"),
    [
        pytest.param("train_closure", [], "G", id="a_closure_the_task_does_not_train"),
        pytest.param("train_solver", [], "stabilizer", id="a_numeric_stabilizer"),
        pytest.param("train_solver", [], "H", id="a_population_that_is_not_learned"),
        pytest.param("simulate", [], "F", id="a_task_with_no_learned_part"),
    ],
)
def test_weights_for_a_component_the_task_does_not_build_are_refused(
    tmp_path: Path, task: str, overrides: list[str], name: str
) -> None:
    weights = _checkpoint(tmp_path / "w.pt")

    with pytest.raises(ValueError, match=rf"weights names \['{name}'\]"):
        compose_case(
            "testing/minimal", [*overrides, f"weights.{name}={weights}"], task=task
        )


def test_a_reference_with_no_checkpoint_is_refused_before_the_run_starts(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError, match=r"weights\.F: .*holds no optimal"):
        compose_case("testing/minimal", [f"weights.F={tmp_path}"], task="train_closure")
