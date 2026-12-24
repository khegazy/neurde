# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Every case under `simulations/`, composed and built.

The one place the whole shelf is composed (tests/README.md, Layout): each case that can
be composed on its own validates as a `NeurdeRunConfig`, finds the initialize module of
its group and builds a solver (`neurde.apps.check` composes a case whose obstacles
or walls the solver cannot build; this is the test that does not). The
finite-volume cases also build their policy.
A case whose grid is derived by the `optimize_grid` app composes only after it has run;
`tests/runtime/hydra/test_optimal_grid.py` covers it.
"""

from __future__ import annotations

import pytest
from neurde.config.common.discretization import resolve_discretization
from neurde.config.components.solver import FiniteVolumeSolverConfig
from neurde.config.finite_volume_policy_models import (
    DugksTransportConfig,
    SemiLagrangianTransportConfig,
)
from neurde.config.project import Project, case_group, group_module_path
from neurde.config.task_models import TrainSolverTaskConfig
from neurde.simulation.access import solver_of
from tests.support.cases import compose_case, solver_config_of
from tests.support.solvers import fresh_solver_for, steps_from_case_initialize

# A build that takes more than a few seconds on CPU.
_SLOW_BUILD = {"engines/scramjet"}
# Two accepted steps that take more than a few seconds on CPU (measured at 5 s or
# more, or not finished in four minutes): large grids, 3D, or a long-running body.
_SLOW_STEP = {
    "acoustic/at_quadrupole",
    "acoustic/flow_cylinder",
    "acoustic/xia-homogeneous",
    "acoustic/xia-layered",
    "compressible_mhd/blast_wave",
    "compressible_mhd/orszag_tang_dugks",
    "compressible_mhd/orszag_tang_sl",
    "compressible_mhd/random_turbulence",
    "engines/scramjet",
    "flow_around_objects/cylinder",
    "flow_around_objects/cylinder_acoustic",
    "flow_around_objects/cylinder_dugks",
    "flow_around_objects/cylinder_mesh",
    "flow_around_objects/cylinder_oscillating",
    "flow_around_objects/naca0012",
    "homogeneous_isotropic_turbulence/Re-1k_Ma-1en1_linear_forced_3d",
    "homogeneous_isotropic_turbulence/Re-1k_Ma-1en1_random_modes_forced_3d",
    "homogeneous_isotropic_turbulence/Re-50k_Ma-1en1_3d",
    "homogeneous_isotropic_turbulence/compressible_decay_3d",
    "ibm/cylinder_expand",
    "ibm/cylinder_link_wall",
    "ibm/cylinder_finite_volume",
    "ibm/cylinder_ma2",
    "ibm/cylinder_mesh",
    "ibm/cylinder_stationary",
    "ibm/sphere",
    "ibm/sphere_link_wall",
    "ibm/thermal_couette",
    "ibm/thermal_couette_link_wall",
    "isentropic_vortex/default",
    "isentropic_vortex/finite_volume_3d",
    "kolmogorov/Re-50k_Ma-1en1",
    "lodi/angular_wave",
    "mhd/vortex_3d",
    "oblique_riemann/boosted",
    "oblique_riemann/default",
    "oblique_riemann/diagonal_3d",
    "sod/default",
    "sod/finite_volume_3d",
    "taylor_green_vortex/Re-1600_Ma-1en1_3d",
    "taylor_green_vortex/Re-50k_Ma-1en1",
    "doubly_periodic/shear_layer",
}
# Cases that stay on the shelf and do not run in the fixed gauge of the finite-volume
# solver: they blow up or fail before the end time (the Sedov ones raise a
# ZeroDivisionError at the first step).
_NOT_RUNNABLE_FIXED_GAUGE = {
    "sedov/default",
    "sedov/kallikounis_2022",
    "strong_shock/default",
    "oblique_riemann/strong_shock",
    "double_mach_reflection/default",
    "lax/default",
    "shu_osher/default",
    "rmi_heavy_to_light/default",
    "isentropic_vortex/fast",
    "flow_around_objects/cylinder_sl",
}
# Authored only to train a surrogate: no initializer, so nothing to step.
_TRAIN_ONLY = {
    "flow_around_objects/cylinder_synthetic_pretrain",
    "mhd/orszag_tang_vortex_synthetic_pretrain",
}

EVERY_CASE = [
    f"{path.parent.name}/{path.stem}"
    for path in sorted(Project.current().simulations.glob("*/*.yaml"))
]

_NOTHING_TO_TRAIN = {
    case
    for case in EVERY_CASE
    if "/solver: finite_volume"
    in (Project.current().simulations / f"{case}.yaml").read_text()
}
"""The finite-volume cases: a solver that is not learned has no loss to name."""

_DOWNLOADS = {
    case
    for case in EVERY_CASE
    if "\nassets:" in (Project.current().simulations / f"{case}.yaml").read_text()
}
"""The cases that read external files: they build once the files are in the cache, which
the first build fetches from the network. They compose here, and the medium of a field
is built from local files by `tests/physics_schemes/acoustic/test_medium_field.py`."""

_TRAJECTORY_FILES = {
    case
    for case in EVERY_CASE
    if "kind: Mask" in (Project.current().simulations / f"{case}.yaml").read_text()
}
"""The cases whose geometry and first frame are a trajectory file of another solver's
data, which the repository does not ship: they compose here, and are built and stepped
on a small synthetic trajectory by
`tests/simulations/test_porosity_packed_channel.py`."""

FINITE_VOLUME_CASES = (
    "sod/default",
    "sod/finite_volume_3d",
    "leblanc/default",
    "oblique_riemann/default",
    "isentropic_vortex/default",
    "testing/finite_volume_2d_uniform",
    "testing/finite_volume_raw_sod",
)


@pytest.mark.parametrize("case", EVERY_CASE)
def test_every_case_composes_and_finds_its_initialize_module(case: str) -> None:
    run_cfg = compose_case(case)
    assert run_cfg.simulation_name == case
    assert run_cfg.task.name == "simulate"
    assert run_cfg.simulation.solver.type in {"lbm", "finite_volume", "surrogate"}
    assert run_cfg.precision.dtype
    assert group_module_path(case_group(run_cfg.simulation_name), "initialize")


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(case, marks=pytest.mark.slow if case in _SLOW_BUILD else ())
        for case in EVERY_CASE
        if case not in _NOTHING_TO_TRAIN | _DOWNLOADS | _TRAJECTORY_FILES
    ],
)
def test_every_case_builds_a_solver_that_holds_what_its_losses_name(case: str) -> None:
    """A loss reads the targets by name, so a name the run does not hold (a diagnostic
    the case never asks for under `output_variables`, a population its physics lacks)
    fails at the first training step, not at compose or build."""
    task = compose_case(case, task="train_solver").task
    assert isinstance(task, TrainSolverTaskConfig)
    train = task.train
    solver = fresh_solver_for(case)

    held = set(solver_of(solver).field_catalog.names())
    named = {
        name
        for term in (train.loss or {}).values()
        if isinstance(term.envelope.observables, list)
        for name in term.envelope.observables
        if name != "all"  # the whole prediction, not a field
    }
    assert named - held == set()


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            case,
            marks=(
                pytest.mark.skip(
                    reason="does not run in the fixed gauge: "
                    "docs/notes/issues/finite_volume_cases_that_need_a_moving_frame.md"
                )
                if case in _NOT_RUNNABLE_FIXED_GAUGE
                else pytest.mark.slow
                if case in _SLOW_STEP
                else ()
            ),
        )
        for case in EVERY_CASE
        if case not in _TRAIN_ONLY | _DOWNLOADS | _TRAJECTORY_FILES
    ],
)
def test_every_case_takes_two_steps_from_its_own_initializer(case: str) -> None:
    """What a build cannot show: a boundary, obstacle or driver that reads the run when
    it steps (a parameter the case never states, a frame it is not in)."""
    run_cfg = compose_case(case)
    discretization = resolve_discretization(run_cfg.simulation.discretization)
    solver = fresh_solver_for(case)

    taken = steps_from_case_initialize(solver, run_cfg, discretization, steps=2)

    assert taken == 2


# The 3D lattice-Boltzmann cases at full size are slow (128^3, 64^3), so the test above
# only reaches them under `-m slow`. A small grid of each steps in seconds, which keeps
# the 3D velocity sets, boundaries and obstacles stepped by default. (The 3D finite-volume
# case is stepped small by `tests/solver/finite_volume/test_rollout.py`.) An obstacle is placed in
# cells, so the spheres need a grid they still fit.
SMALL_3D_GRIDS = {
    "homogeneous_isotropic_turbulence/Re-1k_Ma-1en1_linear_forced_3d": [8, 8, 8],
    "homogeneous_isotropic_turbulence/Re-1k_Ma-1en1_random_modes_forced_3d": [8, 8, 8],
    "homogeneous_isotropic_turbulence/Re-50k_Ma-1en1_3d": [8, 8, 8],
    "taylor_green_vortex/Re-1600_Ma-1en1_3d": [8, 8, 8],
    "mhd/vortex_3d": [8, 8, 8],
    "ibm/sphere": [24, 24, 24],
    "ibm/sphere_link_wall": [24, 24, 24],
}


@pytest.mark.parametrize("case", sorted(SMALL_3D_GRIDS))
def test_a_3d_lbm_case_takes_two_steps_on_a_small_grid(case: str) -> None:
    grid = f"discretization.spatial.grid={SMALL_3D_GRIDS[case]}".replace(" ", "")
    run_cfg = compose_case(case, [grid])
    discretization = resolve_discretization(run_cfg.simulation.discretization)
    solver = fresh_solver_for(case, grid)

    taken = steps_from_case_initialize(solver, run_cfg, discretization, steps=2)

    assert taken == 2


@pytest.mark.parametrize("case", FINITE_VOLUME_CASES)
def test_a_finite_volume_case_composes_to_a_transport_config(case: str) -> None:
    run_cfg = compose_case(case)
    assert isinstance(
        solver_config_of(run_cfg, FiniteVolumeSolverConfig).transport,
        DugksTransportConfig | SemiLagrangianTransportConfig,
    )
