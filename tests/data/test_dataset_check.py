# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Dataset discovery and verification helpers."""

from __future__ import annotations

from pathlib import Path

import pytest
from neurde.data.dataset_check import verify_run_config
from neurde.io.dataset.paths import simulation_dir
from neurde.io.dataset.resolve import resolve_dataset_file
from tests.support.cases import compose_case, compose_synthetic_learned_closure
from tests.support.rollout_files import tier_slot


def test_discover_rollout_slot(tmp_path: Path) -> None:
    sim = tmp_path / "sim"
    tier_slot(sim, "full", [4, 4])
    assert (
        resolve_dataset_file(sim, data_tier=None, spatial_resolution=None)
        == "tiers/full/rollout.h5"
    )


def test_verify_simulate_missing_dir() -> None:
    run_cfg = compose_case(
        "acoustic/mvp", ["paths.data_root=/nonexistent/neurde_data_root"]
    )
    result = verify_run_config(run_cfg)
    assert result.ok
    assert not result.errors
    assert not result.warnings


def test_verify_skips_rollout_for_synthetic() -> None:
    run_cfg = compose_synthetic_learned_closure("paths.data_root=/nonexistent/root")
    result = verify_run_config(run_cfg)

    assert result.ok
    assert not result.errors
    assert any("Synthetic equilibrium" in msg for msg in result.warnings)


def test_verify_requires_max_steps_for_synthetic() -> None:
    run_cfg = compose_synthetic_learned_closure("task.train.loop.max_steps=null")
    result = verify_run_config(run_cfg)

    assert not result.ok
    assert any("max_steps" in msg for msg in result.errors)


def test_verify_refuses_the_scheduler_that_takes_its_length_from_the_epochs() -> None:
    """A synthetic stream is one epoch of one step, so ``OneCycleLR`` would run one
    step."""
    run_cfg = compose_synthetic_learned_closure("scheduler=onecycle_lr")

    result = verify_run_config(run_cfg)

    assert not result.ok
    assert any("OneCycleLR" in msg for msg in result.errors)


@pytest.mark.parametrize("preset", ["cosine_annealing", "step_lr", "rex"])
def test_verify_accepts_a_scheduler_that_counts_steps(preset: str) -> None:
    """The shipped cosine preset is ``CosineAnnealingLR`` with ``T_max`` in optimizer
    steps, so a synthetic stream runs it as it is."""
    run_cfg = compose_synthetic_learned_closure(f"scheduler={preset}")

    result = verify_run_config(run_cfg)

    assert result.ok
    assert not result.errors


def test_verify_skips_rollout_for_a_synthetic_eval_dataset() -> None:
    """An eval task has no trainer scheduler to check, so only the skip is reported."""
    run_cfg = compose_case(
        "testing/minimal",
        ["task.eval.dataset.data_type=synthetic_equilibrium"],
        task="eval_solver",
    )

    result = verify_run_config(run_cfg)

    assert result.ok
    assert not result.errors
    assert any("Synthetic equilibrium" in msg for msg in result.warnings)


def test_verify_locates_the_dataset_in_the_simulation_directory_of_the_run() -> None:
    """The check and the run name one directory, also for a config that carries no
    ``case.simulation_subdir`` of its own."""
    run_cfg = compose_case(
        "testing/minimal",
        ["paths.data_root=/nonexistent/neurde_data_root"],
        task="train_solver",
    )
    unfiled = run_cfg.model_copy(deep=True)
    unfiled.case.simulation_subdir = None

    result = verify_run_config(unfiled)

    assert result.simulation_dir == str(simulation_dir(unfiled))
    assert result.simulation_dir == str(simulation_dir(run_cfg))
    assert not result.ok
    assert any("Simulation directory not found" in msg for msg in result.errors)


def test_verify_honours_an_explicit_dataset_path(tmp_path: Path) -> None:
    sim = tmp_path / "sim"
    rollout = tier_slot(sim, "full", [4, 4])
    run_cfg = compose_case(
        "testing/minimal", [f"paths.dataset_path={rollout}"], task="train_solver"
    )

    result = verify_run_config(run_cfg)

    assert result.simulation_dir == str(sim.resolve())
    assert result.resolved_path == str(rollout)
