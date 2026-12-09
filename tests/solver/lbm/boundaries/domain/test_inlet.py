# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The velocity / density / temperature inlet (`...boundaries.domain.inlet`) on the
real solver of a freestream case: the face it writes, how it keeps its own
Levermore warm start, and that it stays differentiable.
"""

from __future__ import annotations

import pytest
import torch
from neurde.config.common.boundary_conditions import FaceSpec
from neurde.fields import Fields
from neurde.solver.lbm.boundaries.domain.inlet import Inlet
from neurde.solver.lbm.solver import LBMSolver
from neurde.utils.newton.warm_start import BULK, LambdaWarmStart
from tests.support.assertions import present
from tests.support.contexts import CPU64
from tests.support.ibm import cylinder_ibm_solver, lattice_fields
from tests.support.lbm import boundary_of, face_boundary_solver, lbm_solver

GRID = (16, 16)
LINK_WALL = "ibm/cylinder_link_wall"


def test_inlet_writes_the_freestream_and_the_equilibrium_of_its_face() -> None:
    solver = cylinder_ibm_solver(case=LINK_WALL, grid=GRID, radius=3.0)
    solver = lbm_solver(solver)
    fields = lattice_fields(
        GRID,
        velocity=[0.0, 0.0],
        dists={
            "F": torch.rand(1, 9, *GRID, dtype=torch.float64),
            "G": torch.rand(1, 9, *GRID, dtype=torch.float64),
        },
        density=1.3,
        temperature=0.3,
    )

    out = boundary_of(solver, Inlet)(solver, fields)

    assert float(out.observables["velocity"][0, 0, 0].min()) > 0.0
    assert float(out.observables["velocity"][0, 1, 0].abs().max()) == 0.0
    torch.testing.assert_close(
        out.observables["density"][:, :, 0, :],
        torch.ones(1, 1, GRID[1], dtype=torch.float64),
    )
    feq = solver.equilibrium_at_observables(
        "F", out.observables, fields=out, context="test"
    )
    torch.testing.assert_close(out.dists["F"][:, :, 0, :], feq[:, :, 0, :])
    assert torch.isfinite(out.dists["G"]).all()


def test_inlet_stays_differentiable_in_what_it_is_handed() -> None:
    """The face update is out of place: a loss on the result reaches the inputs."""
    solver = cylinder_ibm_solver(case=LINK_WALL, grid=GRID, radius=3.0)
    generator = torch.Generator().manual_seed(0)
    density = (1.0 + 0.05 * torch.rand(1, 1, *GRID, generator=generator)).to(
        torch.float64
    )
    dist_f = torch.rand(1, 9, *GRID, generator=generator, dtype=torch.float64)
    dist_g = torch.rand(1, 9, *GRID, generator=generator, dtype=torch.float64)
    for leaf in (density, dist_f, dist_g):
        leaf.requires_grad_(True)
    fields = lattice_fields(
        GRID, velocity=[0.0, 0.0], dists={"F": dist_f, "G": dist_g}, temperature=0.2
    )
    fields.observables["density"] = density

    out = boundary_of(solver, Inlet)(lbm_solver(solver), fields)
    (
        out.observables["density"].sum() + out.dists["F"].sum() + out.dists["G"].sum()
    ).backward()

    assert density.grad is not None
    assert dist_f.grad is not None


def test_inlet_g_warm_start_is_sliced_to_the_face_and_kept_apart_from_the_bulk() -> (
    None
):
    """Bulk ``G`` multipliers are face-sliced before the solve, the inlet's own are the
    face-sized result, and the bulk carry is not written (d859e0f6)."""
    solver = cylinder_ibm_solver(case=LINK_WALL, grid=GRID, radius=3.0)
    solver = lbm_solver(solver)
    inlet = boundary_of(solver, Inlet)
    thermal = solver.equilibria["G"]

    def state() -> Fields:
        return lattice_fields(
            GRID,
            velocity=[0.0, 0.0],
            dists={
                "F": torch.rand(1, 9, *GRID, dtype=torch.float64),
                "G": torch.rand(1, 9, *GRID, dtype=torch.float64),
            },
        )

    inlet(solver, state())  # a cold solve tells how many multipliers there are
    constraints = int(present(thermal.warm_start("inlet").lambdas).shape[1])
    # The equilibrium of the same held values is remembered while the parameters stay as
    # they were, and a bracket now gives the same parameters back. Drop it to solve again.
    thermal.reset_state()
    thermal.set_warm_start(LambdaWarmStart(), region="inlet")
    bulk = torch.randn(1, constraints, *GRID, dtype=torch.float64)
    thermal.seed_warm_start(bulk.clone())
    thermal.warm_start(BULK).lambdas_converged_mask = torch.ones(
        1, 1, *GRID, dtype=torch.bool
    )

    inlet(solver, state())

    face_carry = thermal.warm_start("inlet").lambdas
    assert face_carry is not None
    assert face_carry.shape == (1, constraints, *GRID)
    assert torch.isfinite(face_carry[:, :, 0, :]).all()
    assert torch.equal(present(thermal.warm_start(BULK).lambdas), bulk)


@pytest.mark.parametrize("grid", [(16, 12), (8, 8)])
def test_the_inlet_mask_covers_the_low_x_face_of_the_grid(
    grid: tuple[int, int],
) -> None:
    inlet = Inlet.from_face_specs(2, [FaceSpec(axis=0, side="low")], numeric=CPU64)

    inlet.create_mask(grid)

    assert inlet.mask.shape == grid
    assert inlet.mask[0, :].all()


def _inlet_on_a_case_with_no_freestream_speed() -> tuple[Inlet, Fields, LBMSolver]:
    """A compressible case that authors no Mach number or reference velocity, so its
    parameters have no freestream speed for an inlet to prescribe."""
    grid = (8, 4)
    solver = face_boundary_solver(
        "inlet", grid=grid, side="low", axis="x", case="testing/minimal_compressible"
    )
    fields = lattice_fields(
        grid,
        velocity=[0.0, 0.0],
        dists={
            "F": torch.rand(1, 9, *grid, dtype=torch.float64),
            "G": torch.rand(1, 9, *grid, dtype=torch.float64),
        },
        density=1.0,
        temperature=1.0,
    )
    return boundary_of(solver, Inlet), fields, lbm_solver(solver)


def test_an_inlet_with_no_freestream_speed_refuses_instead_of_inventing_one() -> None:
    """The inlet used to prescribe 0.1 lattice units when the parameters stated no
    speed, in whatever unit system the case was in."""
    inlet, fields, solver = _inlet_on_a_case_with_no_freestream_speed()

    with pytest.raises(ValueError, match="freestream speed"):
        inlet(solver, fields)


def test_an_inlet_whose_normal_velocity_is_driven_needs_no_freestream_speed() -> None:
    """A track that drives the face's normal velocity is the speed: nothing else is
    asked of the parameters."""
    inlet, fields, solver = _inlet_on_a_case_with_no_freestream_speed()
    inlet.set_driven("x", "low", "velocity.x", 0.05)

    out = inlet(solver, fields)

    torch.testing.assert_close(
        out.observables["velocity"][0, 0, 0],
        torch.full((4,), 0.05, dtype=torch.float64),
    )


@pytest.mark.parametrize(
    ("case", "mass", "other"),
    [
        ("testing/minimal_swe", "height", "density"),
        ("testing/minimal_weakly", "density", "height"),
    ],
)
def test_an_inlet_is_driven_on_the_mass_its_physics_has(
    case: str, mass: str, other: str
) -> None:
    """A track drives the depth of a shallow-water inlet and the density of the rest;
    the other would animate nothing, so it is refused."""
    solver = face_boundary_solver("inlet", grid=(16, 8), side="low", case=case)
    inlet = boundary_of(solver, Inlet)

    inlet.set_driven("x", "low", mass, 1.5)

    with pytest.raises(ValueError, match=other):
        inlet.set_driven("x", "low", other, 1.5)


def test_a_free_mass_inlet_reads_the_interiors_mass_and_rebuilds_the_unknowns() -> None:
    """`mass: free` prescribes the velocity, reads the mass off the first interior node,
    and sets the channels that come in through the face to the equilibrium there plus
    the interior's departure from its own; every other channel stays."""
    solver = cylinder_ibm_solver(
        case=LINK_WALL,
        grid=GRID,
        radius=3.0,
        extra=("++case.boundary_conditions.x.low.mass=free",),
    )
    solver = lbm_solver(solver)
    lattice = solver.lattice
    generator = torch.Generator().manual_seed(4)
    streamed = {
        label: 0.1 + torch.rand(1, 9, *GRID, generator=generator, dtype=torch.float64)
        for label in ("F", "G")
    }
    fields = lattice_fields(
        GRID,
        velocity=[0.0, 0.0],
        dists={label: dist.clone() for label, dist in streamed.items()},
        density=1.3,
        temperature=0.3,
    )
    fields.observables["density"][:, :, 1, :] = (
        1.7  # the interior differs from the face
    )

    out = boundary_of(solver, Inlet)(solver, fields)

    torch.testing.assert_close(
        out.observables["density"][:, :, 0, :], out.observables["density"][:, :, 1, :]
    )
    assert float(out.observables["density"][:, :, 0, :].mean()) == pytest.approx(1.7)
    assert float(out.observables["velocity"][0, 0, 0].min()) > 0.0
    unknown = lattice.inflow_channels(0, -1.0)
    assert len(unknown) == 3
    for label in ("F", "G"):
        eq = solver.equilibrium_at_observables(
            label, out.observables, fields=out, context="test"
        )
        expected = streamed[label].clone()
        expected[:, unknown, 0, :] = (
            eq[:, unknown, 0, :]
            + streamed[label][:, unknown, 1, :]
            - eq[:, unknown, 1, :]
        )
        torch.testing.assert_close(out.dists[label], expected)


def test_a_free_mass_inlet_has_no_mass_to_drive() -> None:
    solver = cylinder_ibm_solver(
        case=LINK_WALL,
        grid=GRID,
        radius=3.0,
        extra=("++case.boundary_conditions.x.low.mass=free",),
    )
    with pytest.raises(ValueError, match="takes its 'density' from the interior"):
        boundary_of(solver, Inlet).set_driven("x", "low", "density", 1.1)


def test_inlet_refuses_a_side_that_is_not_low_or_high() -> None:
    with pytest.raises(ValueError, match="0 or 1"):
        Inlet(N_spatial_dims=2, dimensions=[0], boundaries=[2], numeric=CPU64)
