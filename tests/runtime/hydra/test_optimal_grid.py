# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/runtime/hydra/optimal_grid.py`: the optimal grid as a preprocessing step, written
by the `optimize_grid` task and read back when a case composes.

Drives the same path as

    python -m neurde.apps.optimize_grid case=testing/minimal_weakly_optimal
    python -m neurde.apps.simulate      case=testing/minimal_weakly_optimal

in-process: compose the `optimize_grid` task, derive the grid, write the preprocessing
file, then compose `simulate` on the same case and build its solver. Pins that the
derived grid reaches the solver, that the realized relaxation time is the planned
one, and that a missing or stale file is refused rather than run on.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from neurde.config.common.units import UnitsConfig
from neurde.logging import NeurdeProcessLog
from neurde.runtime.hydra.compose import compose_cfg
from neurde.runtime.hydra.optimal_grid import (
    MARKER_KEY,
    OPTIMAL_GRID_FILENAME,
    PREPROCESSING_DIRNAME,
    optimal_grid_is_current,
    optimal_grid_path,
)
from neurde.simulation.access import kinetic_solver_of
from tests.support.assertions import narrow, present
from tests.support.optimal_grid import (
    OPTIMAL_CASE,
    OPTIMAL_CASE_STEPS,
    compose_after_optimal_derived,
    derive_optimal_grid_file,
    expected_tau_target_plan,
    optimal_compose_overrides,
    resolved_time,
)
from tests.support.solvers import build_solver

LOG = NeurdeProcessLog.null("tests.optimize_grid")


def test_the_optimize_task_sees_the_bare_marker(tmp_path: Path) -> None:
    """The app must derive the grid, so compose does not fill it for this task."""
    run_cfg = compose_after_optimal_derived(OPTIMAL_CASE, "optimize_grid", tmp_path)
    assert run_cfg.case.discretization.optimal is not None
    assert run_cfg.case.discretization.spatial.grid is None
    marker = compose_cfg(
        optimal_compose_overrides(OPTIMAL_CASE, "optimize_grid", tmp_path)
    )[MARKER_KEY]
    assert Path(marker["file"]) == optimal_grid_path(OPTIMAL_CASE, tmp_path)
    assert len(marker["fingerprint"]) == 16


def test_preprocessing_file_lives_in_the_case_preprocessing_folder() -> None:
    path = optimal_grid_path("taylor_green_vortex/Re-50k_Ma-1en1")
    assert path.parts[-4:] == (
        "taylor_green_vortex",
        PREPROCESSING_DIRNAME,
        "Re-50k_Ma-1en1",
        OPTIMAL_GRID_FILENAME,
    )
    assert path.parts[-5] == "simulations"


def test_simulate_runs_on_the_derived_grid(tmp_path: Path) -> None:
    """The file's grid reaches the solver, and tau at run time is the planned tau."""
    plan, _ = derive_optimal_grid_file(OPTIMAL_CASE, tmp_path, logger=LOG)
    _, n, tau = expected_tau_target_plan()
    run_cfg = compose_after_optimal_derived(OPTIMAL_CASE, "simulate", tmp_path)
    spatial = run_cfg.case.discretization.spatial
    temporal = run_cfg.case.discretization.temporal
    assert spatial.type == "provided" and spatial.grid == [n, n]
    assert temporal.grid == OPTIMAL_CASE_STEPS
    assert temporal.resolution == pytest.approx(
        resolved_time(plan.result.plan).dt, rel=1e-12
    )
    assert present(
        narrow(run_cfg.case.units, UnitsConfig).characteristic_scales
    ).temperature == pytest.approx(
        (narrow(spatial.resolution, float) / narrow(temporal.resolution, float)) ** 2
    )

    solver, _ = build_solver(run_cfg)
    scales = plan.result.plan.scales
    assert solver.context.units.conversion.characteristic_scales == pytest.approx(
        scales, rel=1e-12
    )
    kinetic_solver_of(solver).physics.update_spatial_variables(solver.context.grid)
    assert float(
        kinetic_solver_of(solver).physics.get_collision_time_scale()
    ) == pytest.approx(tau, rel=1e-12)
    assert solver.context.units.system.validation == "warn"


def test_a_stated_reynolds_length_is_the_derived_domain_and_the_runs(
    tmp_path: Path,
) -> None:
    """The optimizer sizes the grid for a Reynolds number measured on
    ``reference.length`` and covers that length; the run measures the Reynolds number on
    the same one, so the relaxation time it realizes is the planned one."""
    length = "++case.physics.parameters.reference.length=2.0"
    derive_optimal_grid_file(
        OPTIMAL_CASE, tmp_path, logger=LOG, extra_overrides=(length,)
    )
    _, n, tau = expected_tau_target_plan()
    run_cfg = compose_after_optimal_derived(OPTIMAL_CASE, "simulate", tmp_path, length)
    solver, _ = build_solver(run_cfg)
    spatial = run_cfg.case.discretization.spatial

    assert spatial.grid == [n, n]
    assert spatial.length == pytest.approx([2.0, 2.0])
    physics = kinetic_solver_of(solver).physics
    assert float(physics.get_collision_time_scale()) == pytest.approx(tau, rel=1e-12)


def test_a_stated_rectangle_is_the_derived_domain_and_the_runs_reynolds_length(
    tmp_path: Path,
) -> None:
    """The derived grid covers ``discretization.spatial.length`` (a rectangle here), and
    the run measures the Reynolds number on its first side, as the derivation did, so
    the relaxation time it realizes is the planned one."""
    domain = "++case.discretization.spatial.length=[2.0,1.0]"
    plan, _ = derive_optimal_grid_file(
        OPTIMAL_CASE, tmp_path, logger=LOG, extra_overrides=(domain,)
    )
    _, n, tau = expected_tau_target_plan()
    run_cfg = compose_after_optimal_derived(OPTIMAL_CASE, "simulate", tmp_path, domain)
    solver, _ = build_solver(run_cfg)

    assert run_cfg.case.discretization.spatial.grid == [n, round(n / 2)]
    assert solver.context.grid.case.lengths == pytest.approx((2.0, 1.0), rel=0.01)
    assert float(
        kinetic_solver_of(solver).physics.get_collision_time_scale()
    ) == pytest.approx(tau, rel=1e-12)
    assert any("Reynolds length" in line for line in plan.result.audit)


@pytest.mark.parametrize(
    ("override", "axis"),
    [
        ("++case.discretization.spatial.resolution=0.01", "spatial"),
        ("++case.discretization.temporal.resolution=0.001", "temporal"),
    ],
)
def test_an_authored_resolution_beside_a_derived_one_is_refused(
    tmp_path: Path, override: str, axis: str
) -> None:
    derive_optimal_grid_file(OPTIMAL_CASE, tmp_path, logger=LOG)
    with pytest.raises(ValueError, match=f"{axis}.resolution"):
        compose_after_optimal_derived(OPTIMAL_CASE, "simulate", tmp_path, override)


def test_a_temporal_length_sets_the_step_count(tmp_path: Path) -> None:
    length = 0.01
    plan, _ = derive_optimal_grid_file(OPTIMAL_CASE, tmp_path, logger=LOG)
    dt = resolved_time(plan.result.plan).dt
    run_cfg = compose_after_optimal_derived(
        OPTIMAL_CASE,
        "simulate",
        tmp_path,
        "~case.discretization.temporal.grid",
        f"++case.discretization.temporal.length={length}",
    )
    temporal = run_cfg.case.discretization.temporal
    assert temporal.length == pytest.approx(length)
    assert temporal.grid == round(length / present(dt))


def test_missing_file_names_the_command(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not exist.*neurde.apps.optimize_grid"):
        compose_after_optimal_derived(OPTIMAL_CASE, "simulate", tmp_path)


def test_stale_file_is_refused(tmp_path: Path) -> None:
    _, path = derive_optimal_grid_file(OPTIMAL_CASE, tmp_path, logger=LOG)
    document = yaml.safe_load(path.read_text())
    document["source"]["fingerprint"] = "0" * 16
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    with pytest.raises(ValueError, match="Re-run: python -m neurde.apps.optimize_grid"):
        compose_after_optimal_derived(OPTIMAL_CASE, "simulate", tmp_path)


def test_changing_the_physics_on_the_cli_is_refused(tmp_path: Path) -> None:
    """A `case.*` override that moves the physics leaves the derived file stale."""
    derive_optimal_grid_file(OPTIMAL_CASE, tmp_path, logger=LOG)
    with pytest.raises(ValueError, match="Re-run"):
        compose_after_optimal_derived(
            OPTIMAL_CASE, "simulate", tmp_path, "++case.physics.parameters.reynolds=200"
        )


def test_a_grid_stated_beside_the_derived_one_is_refused(tmp_path: Path) -> None:
    """The derived grid would replace it, so what the run did would not be what was
    asked."""
    derive_optimal_grid_file(OPTIMAL_CASE, tmp_path, logger=LOG)
    with pytest.raises(
        ValueError, match=r"derives its grid from discretization\.optimal"
    ):
        compose_after_optimal_derived(
            OPTIMAL_CASE,
            "simulate",
            tmp_path,
            "++case.discretization.spatial.grid=[8,8]",
        )


def test_changing_the_duration_is_not_a_physics_change(tmp_path: Path) -> None:
    derive_optimal_grid_file(OPTIMAL_CASE, tmp_path, logger=LOG)
    run_cfg = compose_after_optimal_derived(
        OPTIMAL_CASE, "simulate", tmp_path, "++case.discretization.temporal.grid=5"
    )
    assert run_cfg.case.discretization.temporal.grid == 5


def test_a_derived_file_is_current_until_the_physics_or_the_schema_moves(
    tmp_path: Path,
) -> None:
    overrides = optimal_compose_overrides(OPTIMAL_CASE, "optimize_grid", tmp_path)
    marker = compose_cfg(overrides)[MARKER_KEY]
    assert not optimal_grid_is_current(marker)

    _, path = derive_optimal_grid_file(OPTIMAL_CASE, tmp_path, logger=LOG)
    assert optimal_grid_is_current(marker)

    moved = compose_cfg([*overrides, "++case.physics.parameters.reynolds=200"])
    assert not optimal_grid_is_current(moved[MARKER_KEY])

    document = yaml.safe_load(path.read_text())
    document["schema_version"] += 1
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    assert not optimal_grid_is_current(marker)
