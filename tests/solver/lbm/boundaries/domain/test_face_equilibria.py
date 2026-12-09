# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The equilibria a domain face writes are solved on the face's cells, not on the grid
(`...boundaries.boundary_ops.solve_planes`).

The reference is the solve a face made before, and still makes for a closure that is not
a function of a cell's observables alone: the grid for ``F`` (a face reads its plane of the
result) and the face or its slab alone for ``G`` (a face-local closure). A cell-local
closure gives the same either way, so the two runs agree, step after step with the
warm start each leaves behind.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from neurde.fields import Fields
from neurde.solver.base import BaseSolver
from neurde.solver.lbm.boundaries.boundary_ops import (
    plane_cells,
    plane_positions,
    solve_planes,
)
from neurde.solver.lbm.boundaries.domain.characteristic_outflow import (
    CharacteristicOutflow,
)
from neurde.solver.lbm.boundaries.domain.inlet import Inlet
from neurde.solver.lbm.boundaries.domain_face import DomainFaceRef
from tests.support.ibm import cylinder_ibm_solver, varied_lattice_fields
from tests.support.lbm import (
    boundary_of,
    domain_boundary,
    face_boundary_solver,
    lbm_solver,
)
from tests.support.solvers import fresh_solver_for, learned_closure_for

GRID = (12, 10)
DT = torch.float64


def _inlet() -> tuple[BaseSolver, Callable[..., Fields]]:
    solver = cylinder_ibm_solver(case="ibm/cylinder_link_wall", grid=GRID, radius=3.0)
    return solver, boundary_of(solver, Inlet)


def _convective() -> tuple[BaseSolver, Callable[..., Fields]]:
    solver = face_boundary_solver(
        "convective_outflow", grid=GRID, speed="fixed", speed_value=0.5
    )
    return solver, domain_boundary(solver)


def _characteristic() -> tuple[BaseSolver, Callable[..., Fields]]:
    solver = fresh_solver_for(
        "lodi/angular_wave",
        "case.boundary_conditions.x.low.rhs=cbc",
        "case.boundary_conditions.x.high.rhs=cbc",
        f"case.discretization.spatial.grid={list(GRID)}".replace(" ", ""),
    )
    return solver, boundary_of(solver, CharacteristicOutflow)


def _pressure_outlet() -> tuple[BaseSolver, Callable[..., Fields]]:
    solver = face_boundary_solver(
        "pressure_outlet",
        grid=GRID,
        mass=1.25,
        temperature=0.2,
        corner_mode="face",
    )
    return solver, domain_boundary(solver)


FACES = {
    "inlet": _inlet,
    "convective": _convective,
    "characteristic": _characteristic,
    "pressure_outlet": _pressure_outlet,
}


def _state(solver: BaseSolver, seed: int) -> Fields:
    """Observables that differ from cell to cell and populations near their weights."""
    solver = lbm_solver(solver)
    lattice = solver.lattice
    weights = lattice.static_weights.reshape(1, -1, 1, 1)
    generator = torch.Generator().manual_seed(seed)
    fields = varied_lattice_fields(GRID, seed=seed)
    for label in solver.dist_labels:
        noise = 1.0 + 0.05 * torch.rand(
            1, lattice.Q, *GRID, generator=generator, dtype=DT
        )
        fields.dists[label] = weights * noise
        fields.dists[f"{label}_collided"] = weights * (
            1.0 + 0.05 * torch.rand(1, lattice.Q, *GRID, generator=generator, dtype=DT)
        )
    return fields


def _two_steps(name: str, *, cell_local: bool) -> Fields:
    solver, face = FACES[name]()
    solver = lbm_solver(solver)
    for equilibrium in solver.equilibria.values():
        equilibrium.cell_local = cell_local
    out = None
    for seed in (0, 1):  # the second starts from what the first left
        out = face(solver, _state(solver, seed))
    assert out is not None
    return out


@pytest.mark.parametrize("name", FACES)
def test_a_face_solved_on_its_cells_is_the_face_solved_as_it_was(name: str) -> None:
    alone = _two_steps(name, cell_local=True)

    as_it_was = _two_steps(name, cell_local=False)

    for label in ("F", "G"):
        if label in alone.dists and label in as_it_was.dists:
            assert torch.isfinite(alone.dists[label]).all()
            torch.testing.assert_close(
                alone.dists[label], as_it_was.dists[label], rtol=1e-7, atol=1e-9
            )


def test_the_slab_of_a_face_is_the_face_and_the_plane_inward_of_it() -> None:
    shape = (6, 5)
    low = plane_cells(shape, 0, 0, True, torch.device("cpu"))
    high = plane_cells(shape, 1, 1, True, torch.device("cpu"))

    assert low.layout == (2, 5) and high.layout == (6, 2)
    assert low.index.tolist() == [*range(0, 5), *range(5, 10)]  # face, interior
    assert high.index.reshape(6, 2)[:, 1].tolist() == [4 + 5 * k for k in range(6)]
    assert high.index.reshape(6, 2)[:, 0].tolist() == [3 + 5 * k for k in range(6)]


def test_a_closure_that_reads_neighbours_is_shown_the_window_it_is_asked_for() -> None:
    """A convolutional closure on a face's plane sees the plane (zero padded), not the
    cells next to it; asked as the grid, it sees them."""
    learned = learned_closure_for(
        "testing/minimal_compressible",
        "model=learned_closure_mlp_g",
        "equilibrium_closure/learned@model.equilibrium_closure.G=cnn_lambda",
        population="G",
        grid=GRID,
    )
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():  # an untrained network is the same everywhere
        for weight in learned.parameters():
            weight.copy_(0.2 * torch.randn(weight.shape, generator=generator))
    fields = varied_lattice_fields(GRID, seed=0)
    cells = plane_cells(GRID, 0, 0, False, torch.device("cpu"))
    plane = Fields.ephemeral(
        dists={},
        mesoscopic={},
        observables=cells.gather_observables(fields.observables),
        like=fields,
    )
    learned(plane)

    windowed = learned.at_cells(
        fields.observables, cells, like=fields, region=None, windowed=True, context="t"
    )
    on_grid = learned.at_cells(
        fields.observables, cells, like=fields, region=None, context="t"
    )

    assert not learned.cell_local
    torch.testing.assert_close(
        windowed, plane.dists[learned.equilibrium_key].reshape(windowed.shape)
    )
    assert not torch.allclose(windowed, on_grid)


def _faces() -> list[DomainFaceRef]:
    return [
        DomainFaceRef.from_lbm(dim, bnd, 2) for dim, bnd in ((0, 0), (0, 1), (1, 0))
    ]


def _grid_planes(eq: torch.Tensor, face: DomainFaceRef, *, slab: bool) -> torch.Tensor:
    """The face's plane (or slab) cut from an equilibrium on the whole grid."""
    axis = face.face.axis
    positions = plane_positions(face.face.boundary_index, GRID[axis], slab=slab)
    return torch.stack([eq.select(2 + axis, k) for k in positions], dim=2 + axis)


@pytest.mark.parametrize("slab", [False, True], ids=["face", "slab"])
@pytest.mark.parametrize("windowed", [False, True], ids=["grid", "window"])
def test_each_face_is_given_its_planes_of_the_equilibrium_on_the_grid(
    slab: bool, windowed: bool
) -> None:
    """Several faces taken together are solved once and split back to the faces."""
    solver = fresh_solver_for(
        "testing/minimal_compressible", "case.discretization.spatial.grid=[12,10]"
    )
    solver = lbm_solver(solver)
    fields = varied_lattice_fields(GRID, seed=4)
    faces = _faces()

    planes = solve_planes(
        solver,
        "F",
        fields.observables,
        faces,
        spatial_shape=GRID,
        slab=slab,
        windowed=windowed,
        like=fields,
        region=None,
        context="test",
    )

    expected = solver.equilibrium_at_observables(
        "F", fields.observables, fields=fields, context="test"
    )
    for face, plane in zip(faces, planes):
        want = _grid_planes(expected, face, slab=slab)
        assert plane.shape == want.shape
        torch.testing.assert_close(plane, want, rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize("windowed", [False, True], ids=["grid", "window"])
def test_the_slab_of_a_face_has_two_planes_even_on_an_axis_of_one_cell(
    windowed: bool,
) -> None:
    """``CharacteristicOutflow`` reads the face and its interior plane out of the slab,
    so the slab never has a single plane."""
    grid = (1, 10)
    solver = fresh_solver_for(
        "testing/minimal_compressible", "case.discretization.spatial.grid=[1,10]"
    )
    fields = varied_lattice_fields(grid, seed=4)
    faces = [DomainFaceRef.from_lbm(0, bnd, 2) for bnd in (0, 1)]

    slabs = solve_planes(
        lbm_solver(solver),
        "F",
        fields.observables,
        faces,
        spatial_shape=grid,
        slab=True,
        windowed=windowed,
        like=fields,
        region=None,
        context="test",
    )

    assert [slab.shape[2] for slab in slabs] == [2, 2]


@pytest.mark.parametrize("windowed", [False, True], ids=["grid", "window"])
def test_a_closure_that_reads_neighbours_keeps_multipliers_only_when_it_sees_the_grid(
    windowed: bool,
) -> None:
    """Seen as a window it is solved cold and keeps nothing; seen as the grid it leaves
    the multipliers of the faces' cells behind."""
    solver = fresh_solver_for(
        "testing/minimal_compressible", "case.discretization.spatial.grid=[12,10]"
    )
    solver = lbm_solver(solver)
    closure = solver.equilibria["G"]
    closure.cell_local = False
    fields = varied_lattice_fields(GRID, seed=4)

    solve_planes(
        solver,
        "G",
        fields.observables,
        _faces(),
        spatial_shape=GRID,
        windowed=windowed,
        like=fields,
        region="probe",
        context="test",
    )

    assert (closure.warm_start("probe").lambdas is None) is windowed


def test_a_convective_face_is_the_equilibrium_of_its_observables_cell_by_cell() -> None:
    """The face a transverse variation is written on is not reordered."""
    solver, face = _convective()
    solver = lbm_solver(solver)

    out = face(solver, _state(solver, 2))

    for label in ("F", "G"):
        expected = solver.equilibrium_at_observables(
            label, out.observables, fields=out, context="test"
        )
        torch.testing.assert_close(
            out.dists[label][:, :, -1, :],
            expected[:, :, -1, :],
            rtol=1e-9,
            atol=1e-11,
        )
