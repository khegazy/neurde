# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/physics_schemes/shallow_water`: observable order and the relaxation time."""

from __future__ import annotations

import pytest
import torch
from neurde.config.common.boundary_conditions import FaceSpec
from neurde.config.physics.shallow_water import (
    DEFAULT_KINEMATIC_VISCOSITY,
    ShallowWaterParameters,
)
from neurde.physics_schemes.shallow_water.parameters import (
    ShallowWaterPhysicsParameters,
)
from neurde.physics_schemes.shallow_water.physics import ShallowWater
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.lbm.boundaries.base import BaseBoundary
from neurde.solver.lbm.boundaries.domain import (
    CharacteristicOutflow,
    Neuman,
    Robin,
)
from neurde.solver.lbm.solver import LBMSolver
from pydantic import ValidationError
from tests.support.cases import UNIT_VARIANTS, compose_case
from tests.support.contexts import CPU64, patch_parameter
from tests.support.fields import observable_fields
from tests.support.lbm import lbm_solver
from tests.support.obstacles import case_obstacles
from tests.support.physics import physics_for
from tests.support.relaxation import lattice_time_scales
from tests.support.solvers import (
    build_solver,
    fresh_solver_for,
    rollout_from_case_initialize,
    solver_units,
    startup_validation_report,
)


def test_shallow_water_core_observable_order() -> None:
    """Observable order drives the recorder's layout."""
    assert ShallowWater.core_observables(2) == ["height", "velocity", "temperature"]


def test_shallow_water_tau_follows_the_lattice_temperature() -> None:
    """
    The shallow-water tau is ``1/2 + nu_l / theta_0``.

    Only D2Q9 is exercised here (D1Q3 is in test_one_dimension.py): a theta_0 != 1/3
    shallow-water run is not a supported configuration.
    """
    physics = physics_for(
        ShallowWater,
        {
            "gravity": 9.81,
            "reynolds": 100.0,
            "Fr": 0.3,
            "reference": {"height": 1.0},
        },
        grid=(16, 16),
    )

    assert physics.kinematic_viscosity_lattice is not None
    nu_l = float(physics.kinematic_viscosity_lattice)
    raw_tau = float(physics.get_collision_time_scale())
    assert raw_tau == pytest.approx(0.5 + nu_l / (1.0 / 3.0), rel=1e-14)


SHALLOW_WATER = {"gravity": 9.81, "reference": {"height": 1.0}}


def test_a_viscosity_is_authored_once() -> None:
    """Both inputs give two answers for one number; the case says which it means."""
    with pytest.raises(ValidationError, match="not both"):
        ShallowWaterParameters.model_validate(
            {**SHALLOW_WATER, "kinematic_viscosity": 0.1, "reynolds": 100.0}
        )


def test_a_case_with_no_viscosity_composes_the_default_one() -> None:
    """The default is in the composed config, so what runs is what the config says."""
    parameters = ShallowWaterParameters.model_validate(SHALLOW_WATER)

    assert parameters.kinematic_viscosity == DEFAULT_KINEMATIC_VISCOSITY
    assert parameters.reynolds is None


def test_a_reynolds_number_scales_the_viscosity_by_the_cells_along_the_first_axis() -> (
    None
):
    """``nu_l = U L / Re`` with ``U = Fr sqrt(g h)`` and ``L`` the first axis' cells."""
    physics = physics_for(
        ShallowWater,
        {**SHALLOW_WATER, "Fr": 0.3, "reynolds": 100.0},
        grid=(16, 8),
    )

    celerity = (9.81 * 1.0) ** 0.5
    assert physics.kinematic_viscosity_lattice is not None
    assert float(physics.kinematic_viscosity_lattice) == pytest.approx(
        0.3 * celerity * 16 / 100.0, rel=1e-14
    )


GRAVITY = 0.04
THETA_0 = 1.0 / 3.0


def independent_gradient(psi: torch.Tensor) -> torch.Tensor:
    """``(1/theta_0) sum_i w_i c_i psi(x + c_i)`` written out for D2Q9: the equation."""
    weights = {(0, 0): 4 / 9}
    weights.update({(a, b): 1 / 9 for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))})
    weights.update({(a, b): 1 / 36 for a in (-1, 1) for b in (-1, 1)})
    out = torch.zeros(psi.shape[0], 2, *psi.shape[2:], dtype=psi.dtype)
    for (a, b), w in weights.items():
        neighbour = torch.roll(psi, shifts=(-a, -b), dims=(2, 3))[:, 0]
        out[:, 0] += w * a * neighbour / THETA_0
        out[:, 1] += w * b * neighbour / THETA_0
    return out


SWE_GRID = (12, 10)


def swe_solver(*extra: str):
    return fresh_solver_for(
        "testing/minimal_swe",
        f"case.physics.parameters.gravity={GRAVITY}",
        f"case.discretization.spatial.grid=[{SWE_GRID[0]},{SWE_GRID[1]}]",
        *extra,
    )


def swe_state(seed: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    height = 1.0 + 0.2 * torch.rand(1, 1, *SWE_GRID, generator=generator).double()
    velocity = 0.05 * torch.randn(1, 2, *SWE_GRID, generator=generator).double()
    return height, velocity


@pytest.mark.parametrize("split", ["lattice", "hydrostatic"])
def test_one_collision_delivers_exactly_the_pressure_force(split: str) -> None:
    """
    ``sum (f' - f) = 0`` and ``sum c (f' - f) = F`` per cell, from the seeded state.

    ``F = -∇(P - P0)``: ``P - theta_0 h`` for Case A, nothing for Case B. It holds only
    if the seed carries the ``-(f* - f_eq) / 2`` shift and the source carries
    ``1 - 1 / (2 tau)`` ([@Hosseini2025, Eqs. 43, 48]), with ``tau`` per cell for Case B.
    """
    solver = swe_solver(f"+case.physics.parameters.pressure_split={split}")
    solver = kinetic_solver_of(solver)
    assert isinstance(solver, LBMSolver)
    height, velocity = swe_state()
    with solver_units(solver):
        fields = solver.make_fields(
            observables={"height": height, "velocity": velocity}, units="lattice"
        )
        fields = solver.prepare_initial_state(fields, resume=False)
        before = fields.dists["F"].clone()
        delta = solver.collide(fields).dists["F_collided"] - before

    c = solver.lattice.grad_abscissae.to(delta)
    force = torch.zeros_like(velocity)
    if split == "lattice":
        force = -independent_gradient(0.5 * GRAVITY * height**2 - THETA_0 * height)
    torch.testing.assert_close(
        delta.sum(1, keepdim=True), torch.zeros_like(height), atol=1e-13, rtol=0
    )
    torch.testing.assert_close(
        torch.einsum("bq...,qd->bd...", delta, c), force, atol=1e-13, rtol=0
    )


@pytest.mark.parametrize("split", ["lattice", "hydrostatic"])
def test_a_fresh_seed_reports_the_stated_velocity(split: str) -> None:
    """``(sum c f + F / 2) / h`` of the seeded populations is the initial velocity."""
    solver = swe_solver(f"+case.physics.parameters.pressure_split={split}")
    solver = kinetic_solver_of(solver)
    assert isinstance(solver, LBMSolver)
    height, velocity = swe_state()
    with solver_units(solver):
        fields = solver.make_fields(
            observables={"height": height, "velocity": velocity}, units="lattice"
        )
        fields = solver.prepare_initial_state(fields, resume=False)
        solver.compute_observables(fields)

    torch.testing.assert_close(fields.observables["height"], height, atol=1e-13, rtol=0)
    torch.testing.assert_close(
        fields.observables["velocity"], velocity, atol=1e-13, rtol=0
    )


def test_the_hydrostatic_split_relaxes_by_the_viscosity_per_cell() -> None:
    """``tau = 1/2 + nu / (P0 / h)`` with ``P0 / h = g h / 2``: the viscosity is
    constant."""
    physics = swe_solver("+case.physics.parameters.pressure_split=hydrostatic").physics
    assert isinstance(physics, ShallowWater)
    assert physics.kinematic_viscosity_lattice is not None
    nu = float(physics.kinematic_viscosity_lattice)
    height = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64).view(1, 1, 3, 1)

    tau = physics.get_collision_time_scale(height=height)

    torch.testing.assert_close(
        (tau - 0.5) * 0.5 * GRAVITY * height, torch.full_like(height, nu)
    )


def test_the_hydrostatic_split_floors_a_negative_viscosity_in_every_cell() -> None:
    """The per-cell time ``nu / (g h / 2)`` is the physics' own statement, so the floor
    that keeps it valid is where the lattice reads it: a negative viscosity
    collides every cell at ``tau = 1/2 + eps``, whatever its depth."""
    solver = swe_solver("+case.physics.parameters.pressure_split=hydrostatic")
    physics = solver.physics
    assert isinstance(physics, ShallowWater)
    height = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64).view(1, 1, 3, 1)
    with solver_units(solver):
        patch_parameter(solver.context, ("kinematic_viscosity",), -0.01)
        tau = physics.get_collision_time_scale(height=height)
        (scale,) = lattice_time_scales(
            physics, observable_fields(height=height).observables
        ).values()

    floor = 0.5 + physics.numeric.eps
    assert bool((tau == floor).all())
    assert bool((scale == floor).all())
    assert tau.shape == height.shape


def _face(condition: type[BaseBoundary]) -> BaseBoundary:
    return condition.from_face_specs(2, [FaceSpec(axis=0, side="low")], numeric=CPU64)


def test_the_physics_refuses_a_decomposed_domain() -> None:
    physics = swe_solver().physics
    with pytest.raises(NotImplementedError, match="decomposition"):
        physics.require_domain(
            periodic_axes=frozenset({0, 1}),
            obstacles=case_obstacles(),
            decomposed=True,
            conditions=(),
        )


def test_the_physics_refuses_a_face_that_sets_no_state_it_can_carry() -> None:
    """
    A zero-gradient face reflects a third of a wave and the thermal faces are a gas's:

    each is named, with what is accepted.
    """
    physics = swe_solver().physics
    for condition in (Neuman, Robin, CharacteristicOutflow):
        with pytest.raises(NotImplementedError, match=condition.__name__):
            physics.require_domain(
                periodic_axes=frozenset({1}),
                obstacles=case_obstacles(),
                decomposed=False,
                conditions=(_face(condition),),
            )


def test_the_physics_differences_with_the_stencil_of_its_solver() -> None:
    solver = swe_solver()
    physics = solver.physics

    assert physics.stencil is lbm_solver(solver).stencil
    assert physics.stencil.periodic_axes == frozenset({0, 1})


def test_the_physics_refuses_a_shifted_lattice() -> None:
    with pytest.raises(NotImplementedError, match="shift"):
        swe_solver("case.lattice.shifts=[0.1,0.0]")


def test_a_pressure_split_is_one_of_the_two_cases() -> None:
    with pytest.raises(ValidationError, match="pressure_split"):
        ShallowWaterParameters.model_validate(
            {**SHALLOW_WATER, "pressure_split": "bogus"}
        )


def test_a_bulk_viscosity_ratio_is_not_negative() -> None:
    with pytest.raises(ValidationError, match="bulk_viscosity_ratio"):
        ShallowWaterParameters.model_validate(
            {**SHALLOW_WATER, "bulk_viscosity_ratio": -0.1}
        )


@pytest.mark.parametrize("split", ["lattice", "hydrostatic"])
def test_one_collision_delivers_the_bed_slope_force_too(split: str) -> None:
    """``sum c (f' - f) = -∇(P - P0) - g h ∇z_b`` with the bed the initial condition gives
    ([@Hosseini2025, Eqs. 5, 6, 25]); ``h`` is the depth over the bed."""
    solver = swe_solver(f"+case.physics.parameters.pressure_split={split}")
    solver = kinetic_solver_of(solver)
    assert isinstance(solver, LBMSolver)
    height, velocity = swe_state()
    generator = torch.Generator().manual_seed(8)
    bed = 0.1 * torch.rand(1, 1, *SWE_GRID, generator=generator).double()
    with solver_units(solver):
        fields = solver.make_fields(
            observables={"height": height, "velocity": velocity, "bed_height": bed},
            units="lattice",
        )
        fields = solver.prepare_initial_state(fields, resume=False)
        before = fields.dists["F"].clone()
        delta = solver.collide(fields).dists["F_collided"] - before

    c = solver.lattice.grad_abscissae.to(delta)
    force = -GRAVITY * height * independent_gradient(bed)
    if split == "lattice":
        force = force - independent_gradient(
            0.5 * GRAVITY * height**2 - THETA_0 * height
        )
    torch.testing.assert_close(
        torch.einsum("bq...,qd->bd...", delta, c), force, atol=1e-13, rtol=0
    )


def test_the_stabilizer_check_reads_the_solvers_frame() -> None:
    """
    The check compares a relaxation time, a lattice number, with the wave celerity and
    the reference speed: in a case in physical units (5 m/s a cell per step) it reads
    them in cells per step, not in m/s beside a lattice tau (D7 of the acoustic
    validation report).
    """
    solver, _ = build_solver(
        compose_case("testing/minimal_swe", UNIT_VARIANTS["SI_scaled"])
    )
    parameters = solver.context.solver_physics_parameters()
    assert isinstance(parameters, ShallowWaterPhysicsParameters)
    celerity = float(parameters.celerity.amax())
    speed = float(parameters.velocity_init.amax())
    report = startup_validation_report(solver)
    assert report is not None
    rows = {row.name: row for row in report.results}

    assert solver.context.units.conversion.C_u == pytest.approx(5.0)
    assert rows["wave celerity limit"].value == pytest.approx(celerity)
    assert rows["reference velocity limit"].value == pytest.approx(speed)


def test_a_shallow_water_run_is_monitored_in_its_height() -> None:
    """The conservation monitor integrates the physics' mass observable, the layer's
    ``height``: a shallow-water run has no ``density`` to sum (the monitor raised
    ``KeyError`` on the first sample), and the volume of its periodic box is kept to the
    monitor's tolerance (``action: fail`` would raise otherwise)."""
    steps = 5
    run_cfg = compose_case(
        "testing/minimal_swe",
        [
            "+conservation_monitor@case.conservation_monitor=closed",
            "++case.conservation_monitor.action=fail",
            f"case.discretization.temporal.grid={steps}",
        ],
    )
    solver, discretization = build_solver(run_cfg)

    _, observables = rollout_from_case_initialize(
        solver, run_cfg, discretization, steps=steps
    )

    assert bool(torch.isfinite(observables["height"]).all())
