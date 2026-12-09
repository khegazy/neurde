# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A finite-volume run in physical units is the same run in the solver's.

A finite-volume case is adaptive, so it has no step to take its time scale from: it states the
scale (`units.characteristic_scales.time`), and the length scale too when one solver
length is not a cell. Everything the case writes in its own units -- the initial
condition, the end time, the face states and coordinates -- is then the solver's by
those scales, and what the rollout returns is in the case's again.
"""

from __future__ import annotations

import pytest
import torch
from neurde.config.common.boundary_conditions import (
    FixedStateFace,
    FixedStripFace,
    MovingMachShockFace,
    OutflowFace,
    SplitFace,
)
from neurde.fields import Fields
from neurde.solver.base import BaseSolver
from neurde.solver.finite_volume.boundaries.ghost_states import (
    SolverScales,
    in_solver_units,
)
from tests.support.cases import (
    SI_DENSITY,
    SI_LENGTH,
    SI_TIME,
    SOD_EOS_TEMPERATURE_SCALE,
    compose_case,
)
from tests.support.fields import initial_fields
from tests.support.finite_volume_solver import SOD_END_TIME, SOD_GRID, sod_overrides
from tests.support.solvers import build_finite_volume
from tests.support.unit_cases import anchor_factors

STEPS = 6
END_TIME = SOD_END_TIME
GRID = (SOD_GRID,)


SEMI_LAGRANGIAN = (
    "~case.solver.transport",
    "++case.solver.transport={type: semi_lagrangian}",
)

TRANSPORTS = pytest.mark.parametrize(
    "transport", [(), SEMI_LAGRANGIAN], ids=["face flux", "semi-Lagrangian"]
)


def sod_rollout(
    system: str,
    *,
    inlet: bool = False,
    steps: int | None = STEPS,
    transport: tuple[str, ...] = (),
) -> tuple[BaseSolver, Fields]:
    """The Sod tube, written in *system*, rolled out for *steps* accepted steps (to its
    end time when ``None``), with the solver that did it (the carrier it returns is in
    the solver's units)."""
    run_cfg = compose_case(
        "sod/default", [*sod_overrides(system, inlet=inlet), *transport]
    )
    solver = build_finite_volume(run_cfg)
    with torch.no_grad():
        fields = solver(
            initial_fields(run_cfg, solver), pred_length=steps, save_results=False
        )
    return solver, fields


@TRANSPORTS
@pytest.mark.parametrize("inlet", [False, True], ids=["open ends", "an inlet face"])
def test_a_physical_run_is_the_lattice_run_in_other_units(
    inlet: bool, transport: tuple[str, ...]
) -> None:
    """The solver takes the same steps on the same numbers, and the case's units are the
    lattice run's times its factor: a density, a pressure, a velocity and the clock."""
    _, lattice = sod_rollout("lattice", inlet=inlet, transport=transport)
    solver, physical = sod_rollout("SI", inlet=inlet, transport=transport)
    factors = anchor_factors("SI", 1, temperature_scale=SOD_EOS_TEMPERATURE_SCALE)

    for name in ("density", "velocity", "temperature", "pressure", "time"):
        torch.testing.assert_close(
            physical.observables[name], lattice.observables[name], rtol=1e-9, atol=1e-12
        )
        torch.testing.assert_close(
            solver.value_in_case_units(name, physical.observables[name]),
            lattice.observables[name] * factors[name],
            rtol=1e-9,
            atol=1e-12,
        )


@TRANSPORTS
def test_a_physical_run_ends_at_the_time_the_case_states(
    transport: tuple[str, ...],
) -> None:
    """The end time is the case's, converted by the loop: not a solver time read as
    one."""
    solver, rollout = sod_rollout("SI", steps=None, transport=transport)

    time = solver.value_in_case_units("time", rollout.observables["time"])

    assert torch.as_tensor(time).flatten()[0].item() == pytest.approx(
        END_TIME * SI_TIME
    )


def cylinder_rollout(system: str) -> tuple[BaseSolver, Fields]:
    """The freestream past the blanked IBM cylinder, written in *system*: a case whose
    inlet is the freestream the physics' reference describes, and whose body keeps a
    reservoir the case gave a density, in its own units."""
    lengths = (0.5, 0.3)
    center, radius = (0.25, 0.15), 0.05
    overrides = ["case.discretization.spatial.grid=[100,60]"]
    scale = 1.0
    if system == "SI":
        factors = anchor_factors("SI", 2, temperature_scale=SOD_EOS_TEMPERATURE_SCALE)
        scale = SI_LENGTH
        overrides += [
            f"case.physics.parameters.reference.density={SI_DENSITY!r}",
            f"case.physics.parameters.reference.temperature={SOD_EOS_TEMPERATURE_SCALE!r}",
            f"+case.physics.parameters.R_specific={factors['R_specific']!r}",
            "case.units={system: SI, characteristic_scales: "
            f"{{density: {SI_DENSITY!r}, temperature: {SOD_EOS_TEMPERATURE_SCALE!r}, "
            f"length: {SI_LENGTH!r}, time: {SI_TIME!r}}}}}",
        ]
    overrides += [
        f"case.discretization.spatial.length={[x * scale for x in lengths]}",
        f"case.obstacles.0.center={[x * scale for x in center]}",
        f"case.obstacles.0.radius={radius * scale!r}",
    ]
    run_cfg = compose_case("ibm/cylinder_finite_volume", overrides)
    solver = build_finite_volume(run_cfg)
    with torch.no_grad():
        fields = solver(
            initial_fields(run_cfg, solver), pred_length=4, save_results=False
        )
    return solver, fields


@pytest.mark.slow
def test_a_physical_cylinder_is_the_lattice_cylinder_in_other_units() -> None:
    """
    The freestream inlet and the obstacle's reservoir density are the case's numbers:

    both are read beside the cells', in the solver's units.
    """
    _, lattice = cylinder_rollout("lattice")
    _, physical = cylinder_rollout("SI")

    for name in ("density", "velocity", "temperature", "time"):
        torch.testing.assert_close(
            physical.observables[name], lattice.observables[name], rtol=1e-9, atol=1e-12
        )


def test_an_adaptive_run_in_a_physical_system_needs_a_time_scale() -> None:
    run_cfg = compose_case(
        "sod/default",
        [*GRID, "case.units={system: SI, characteristic_scales: {density: 1.0}}"],
    )
    with pytest.raises(ValueError, match="characteristic_scales.time"):
        build_finite_volume(run_cfg)


def test_the_scales_are_the_inverse_of_the_run_s_conversion_factors() -> None:
    """A case's value times the scale is the solver's: lengths by 1/C_x, times by
    1/C_t."""
    solver, _ = sod_rollout("SI")

    scales = SolverScales.of(
        solver.context.units, solver.context.units.conversion, mass_observable="density"
    )

    assert scales.length == pytest.approx(1.0 / SI_LENGTH)
    assert scales.time == pytest.approx(1.0 / SI_TIME)
    assert scales.mass == pytest.approx(1.0 / SI_DENSITY)
    assert scales.velocity == pytest.approx(SI_TIME / SI_LENGTH)
    assert scales.pressure == pytest.approx(scales.mass * scales.velocity**2)


# --- the face specs --------------------------------------------------------------------

SCALES = SolverScales(mass=0.5, velocity=4.0, pressure=8.0, length=0.25, time=2.0)


def test_a_fixed_state_is_each_of_its_numbers_by_its_own_factor() -> None:
    face = FixedStateFace(type="fixed_state", state=(2.0, 3.0, 5.0, 7.0))

    assert in_solver_units(face, SCALES).state == (1.0, 12.0, 20.0, 56.0)


def test_a_strip_moves_its_band_its_state_and_its_fallback() -> None:
    fallback = FixedStateFace(type="fixed_state", state=(2.0, 3.0, 5.0))
    face = FixedStripFace(
        type="fixed_strip",
        coord_min=1.0,
        coord_max=2.0,
        state=(2.0, 3.0, 5.0),
        fallback=fallback,
    )

    moved = in_solver_units(face, SCALES)

    assert (moved.coord_min, moved.coord_max) == (0.25, 0.5)
    assert moved.state == (1.0, 12.0, 40.0)
    assert moved.fallback == FixedStateFace(type="fixed_state", state=(1.0, 12.0, 40.0))


def test_a_split_moves_its_threshold_and_both_halves() -> None:
    state = FixedStateFace(type="fixed_state", state=(2.0, 3.0, 5.0))
    face = SplitFace(
        type="split",
        threshold=4.0,
        below_or_equal=state,
        above=OutflowFace(type="outflow"),
    )

    moved = in_solver_units(face, SCALES)

    assert moved.threshold == 1.0
    assert moved.below_or_equal == FixedStateFace(
        type="fixed_state", state=(1.0, 12.0, 40.0)
    )
    assert moved.above == OutflowFace(type="outflow")


def test_a_moving_shock_moves_its_states_front_and_speed_and_not_its_angle() -> None:
    face = MovingMachShockFace(
        type="moving_mach_shock",
        preshock=(2.0, 0.0, 0.0, 5.0),
        postshock=(4.0, 1.0, 1.0, 9.0),
        front0=8.0,
        shock_angle_deg=60.0,
        shock_normal_speed=10.0,
        time_offset_fraction=0.3,
        transition_cells=2.0,
    )

    moved = in_solver_units(face, SCALES)

    assert moved.preshock == (1.0, 0.0, 0.0, 40.0)
    assert moved.postshock == (2.0, 4.0, 4.0, 72.0)
    assert (moved.front0, moved.shock_normal_speed) == (2.0, 40.0)
    assert (moved.shock_angle_deg, moved.time_offset_fraction) == (60.0, 0.3)
    assert moved.transition_cells == 2.0


def test_a_face_without_numbers_is_unchanged() -> None:
    face = OutflowFace(type="outflow")

    assert in_solver_units(face, SCALES) is face
