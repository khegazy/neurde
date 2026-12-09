# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The LBM continuum-IBM manager (`neurde.solver.lbm.continuum_ibm_manager`): what a real
solver's setup builds for mesh and sphere obstacles, and which physics may carry a
thermal immersed-boundary closure."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import trimesh
from neurde.fields import Fields
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.lbm.solver import LBMSolver
from tests.support.ibm import (
    cylinder_ibm_solver,
    lattice_fields,
    lbm_ibm_manager,
    varied_lattice_fields,
)
from tests.support.lbm import lbm_solver
from tests.support.solvers import fresh_solver_for, rollout_from_observables

MESH_2D = "ibm/cylinder_mesh"
MESH_2D_BOX = (
    "case.discretization.spatial.grid=[80,80]",
    "case.obstacles.0.translate=[40.0,40.0,0.0]",
)


PERIODIC_BOX = (
    "~case.boundary_conditions",
    "+case.boundary_conditions={Periodic: {axes: [x, y, z]}}",
)
"""``ibm/sphere`` authors ``Periodic: {dimensions: [...]}``, which no longer
composes."""


def _obstacle_on_minimal_weakly(thermal: str) -> tuple[str, ...]:
    """A momentum-only (single-population) case carrying one continuum-IBM cylinder."""
    return (
        "case.discretization.spatial.grid=[16,16]",
        "+case.obstacles=[{kind: Cylinder, enforcement: continuum_ibm, "
        "control_id: body, center: [8.0, 8.0], radius: 3.0, "
        f"ibm: {{thermal: {thermal}, marker_spacing: 1.0}}}}]",
    )


def test_mesh_obstacle_with_hybrid_neumann_builds_a_ghost_stencil() -> None:
    solver = fresh_solver_for(
        MESH_2D,
        *MESH_2D_BOX,
        "case.obstacles.0.scale=0.4",
        "case.obstacles.0.ibm.thermal=hybrid_neumann",
        "case.obstacles.0.ibm.weight_calibration=none",
    )

    obstacle = lbm_ibm_manager(solver).obstacles[0]

    assert obstacle.ghost_stencil is not None
    assert obstacle.ghost_stencil.n_ghost > 0


def test_mesh_obstacle_with_blanked_interior_keeps_a_live_rim() -> None:
    solver = fresh_solver_for(
        MESH_2D,
        *MESH_2D_BOX,
        "case.obstacles.0.ibm.thermal=none",
        "case.obstacles.0.ibm.interior=blanked",
    )
    manager = lbm_ibm_manager(solver)
    obstacle = manager.obstacles[0]

    blanked = manager.blanked_solid_mask()

    assert obstacle.positions is not None and obstacle.positions.shape[0] >= 8
    assert obstacle.fixed_region is not None
    assert int(obstacle.fixed_region.mask.sum()) > 0
    assert blanked is not None
    assert int(blanked.sum()) < int(obstacle.geometry.mask.sum())
    assert bool((obstacle.geometry.mask & blanked).equal(blanked))


def test_3d_mesh_body_forces_a_freestream_but_not_its_blanked_cells(
    tmp_path: Path,
) -> None:
    stl = tmp_path / "box.stl"
    trimesh.creation.box(extents=[6.0, 6.0, 6.0]).export(stl)
    solver = fresh_solver_for(
        "ibm/sphere",
        "case.discretization.spatial.grid=[24,24,24]",
        *PERIODIC_BOX,
        "~case.obstacles",
        "+case.obstacles=[{kind: Mesh, enforcement: continuum_ibm, control_id: body, "
        f'path: "{stl}", translate: [12.0, 12.0, 12.0], '
        "ibm: {interior: blanked, thermal: none, marker_spacing: 2.0, "
        "weight_calibration: diagonal, stiffness: 1.0}}]",
    )
    manager = lbm_ibm_manager(solver)
    obstacle = manager.obstacles[0]
    assert obstacle.positions is not None and obstacle.positions.shape[-1] == 3
    blanked = manager.blanked_solid_mask()
    assert blanked is not None and blanked.ndim == 3
    assert int(blanked.sum()) < int(obstacle.geometry.mask.sum())

    # A uniform freestream gives the surface markers a nonzero slip.
    force, energy = manager.assemble_sources(
        lattice_fields((24, 24, 24), velocity=[0.05, 0.0, 0.0]), include_energy=False
    )

    assert force is not None and force.shape == (1, 3, 24, 24, 24)
    assert energy is None
    assert float(force.abs().sum()) > 0.0
    assert obstacle.fixed_region is not None
    assert float(force[:, :, obstacle.fixed_region.mask].abs().sum()) == 0.0


def test_cylinder_with_hybrid_neumann_builds_a_ghost_stencil() -> None:
    """An analytic obstacle on a dual-population run gets the ghost cells its adiabatic
    closure reads from."""
    solver = cylinder_ibm_solver(
        grid=(24, 24),
        radius=4.0,
        ibm=["thermal=hybrid_neumann", "marker_spacing=2.0"],
    )

    ghost = lbm_ibm_manager(solver).obstacles[0].ghost_stencil

    assert ghost is not None
    assert ghost.n_ghost > 0


def test_a_hybrid_thermal_fill_gives_the_ghost_cells_the_equilibrium_of_their_filled_temperature() -> (
    None
):
    """The cells the closure fills are the only ones whose ``G`` is set, and what they
    are set to is the equilibrium at the observables the fill left there."""
    grid = (24, 24)
    solver = cylinder_ibm_solver(
        grid=grid, radius=4.0, ibm=["thermal=hybrid_neumann", "marker_spacing=2.0"]
    )
    solver = kinetic_solver_of(solver)
    manager = lbm_ibm_manager(solver)
    stencil = manager.obstacles[0].ghost_stencil
    assert stencil is not None
    fields = varied_lattice_fields(grid, seed=3)
    generator = torch.Generator().manual_seed(7)
    before = 0.1 + torch.rand(1, 9, *grid, generator=generator, dtype=torch.float64)
    fields.dists["G"] = before.clone()
    ghost = stencil.ghost

    manager.apply_hybrid_thermal_post_stream(solver, fields)

    reference = solver.equilibrium_at_observables(
        "G", fields.observables, fields=fields, context="test"
    )
    after = fields.dists["G"]
    assert not torch.equal(after[:, :, ghost], before[:, :, ghost])
    torch.testing.assert_close(
        after[:, :, ghost], reference[:, :, ghost], rtol=1e-8, atol=1e-10
    )
    assert torch.equal(after[:, :, ~ghost], before[:, :, ~ghost])


def test_thermal_ibm_is_rejected_on_a_single_population_physics() -> None:
    """
    A weakly compressible physics has no ``G``: its obstacles must say ``thermal:

    none``.
    """
    with pytest.raises(ValueError, match="dual-pop physics"):
        fresh_solver_for(
            "testing/minimal_weakly", *_obstacle_on_minimal_weakly("t_passive")
        )


def test_momentum_only_ibm_builds_on_a_single_population_physics() -> None:
    solver = fresh_solver_for(
        "testing/minimal_weakly", *_obstacle_on_minimal_weakly("none")
    )

    assert lbm_ibm_manager(solver).obstacles[0].positions is not None


def test_the_velocity_a_step_collides_with_carries_half_the_new_ibm_force() -> None:
    """Before collide the manager assembles the obstacle's force from the velocity the
    populations hold, then reads the observables again with the half step of that force."""
    grid = (32, 32)
    solver = cylinder_ibm_solver(grid=grid)
    manager = lbm_ibm_manager(solver)
    solver = lbm_solver(solver)
    fields = solver.seed_populations_from_observables(
        lattice_fields(grid, velocity=[0.05, 0.0])
    )
    moment = fields.observables["velocity"].clone()

    manager.before_collide(solver, fields)

    force = fields.forcing["momentum_source"]
    assert float(force.abs().sum()) > 0.0
    torch.testing.assert_close(
        fields.observables["velocity"],
        moment + 0.5 * force / fields.observables["density"],
    )


def _periodic_ibm_box(case: str, grid: int) -> tuple[str, ...]:
    """A periodic box of *grid* x *grid* cells holding one momentum-only continuum-IBM
    cylinder at its centre, with no forcing law of the case's."""
    centre = grid / 2
    return (
        *(("~case.physics.forcing_term",) if case == "testing/minimal" else ()),
        f"case.discretization.spatial.grid=[{grid},{grid}]",
        "~case.boundary_conditions",
        "+case.boundary_conditions={Periodic: {axes: [x, y]}}",
        "+case.obstacles=[{kind: Cylinder, enforcement: continuum_ibm, control_id: body, "
        f"center: [{centre}, {centre}], radius: 4.0, "
        "ibm: {thermal: none, marker_spacing: 1.0}}]",
    )


@pytest.mark.parametrize(
    ("case", "temperature", "tolerance"),
    [
        ("testing/minimal_weakly", 1 / 3, 1e-9),
        ("testing/minimal", 1 / 3, 1e-9),
        ("testing/minimal_compressible", 1.0, 2e-2),
    ],
)
def test_an_obstacle_gives_the_fluid_the_momentum_of_its_force(
    case: str, temperature: float, tolerance: float
) -> None:
    """
    A stationary obstacle in a periodic uniform stream: collision and streaming conserve
    momentum, so what the fluid loses is the force the obstacle assembled, step by step.

    Guo's step delivers ``F`` per step, and the velocity it reports carries the half
    step ``F / 2``: ``sum rho u_n = P_0 + sum_{k<=n} F_k + F_n / 2``. The velocity the
    obstacle reads must carry that half step too, or each step is short by
    ``F_{n-1} / (2 tau)`` (the weakly compressible physics applied no source at all, and
    neither physics' observables carried the half step).
    """
    grid, steps, speed = 24, 4, 0.05
    solver = fresh_solver_for(case, *_periodic_ibm_box(case, grid))
    manager = lbm_ibm_manager(solver)
    forces: list[float] = []
    before_collide = manager.before_collide

    def record(solver: LBMSolver, fields: Fields) -> None:
        before_collide(solver, fields)
        forces.append(float(fields.forcing["momentum_source"][:, 0].sum()))

    manager.before_collide = record
    shape = (1, 1, grid, grid)
    observables = {
        "density": torch.ones(shape, dtype=torch.float64),
        "temperature": torch.full(shape, temperature, dtype=torch.float64),
        "velocity": torch.cat(
            [
                torch.full(shape, speed, dtype=torch.float64),
                torch.zeros(shape, dtype=torch.float64),
            ],
            dim=1,
        ),
    }

    results = rollout_from_observables(
        solver,
        observables,
        steps=steps,
        resume_simulation=True,
        equilibrium_start=True,
    )

    momentum = (results["density"] * results["velocity"][:, :1]).sum(dim=(-1, -2))
    initial = speed * grid * grid
    expected = [initial + sum(forces[: n + 1]) + forces[n] / 2 for n in range(steps)]
    assert len(forces) == steps
    scale = abs(sum(forces))
    for got, want in zip(momentum.flatten().tolist(), expected, strict=True):
        assert abs(got - want) < tolerance * scale


@pytest.mark.parametrize("case", ["testing/minimal_swe", "testing/minimal_mhd"])
def test_a_physics_that_takes_no_body_force_refuses_a_continuum_ibm_obstacle(
    case: str,
) -> None:
    """The obstacle's momentum source has nowhere to go on such a physics: it used to be
    assembled each step, shift the equilibrium velocity, and be dropped."""
    with pytest.raises(NotImplementedError, match="momentum source"):
        fresh_solver_for(case, *_periodic_ibm_box(case, 16))
