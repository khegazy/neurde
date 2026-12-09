# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The stencil a face pass reads at a wall (`GhostWalls.mirror_stencil`): the solid side
of a wall face is the reflection of its fluid side, cell by cell, as far out as the
reconstruction reads (one halo for a limited slope, two for the fifth-order schemes)."""

from __future__ import annotations

import pytest
import torch
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.finite_volume_solver import (
    face_stencil,
    finite_volume_solver,
    prepare_trial_dt,
)
from tests.support.solvers import build_finite_volume

NX, NY = 16, 8
SLAB = "{kind: Box, enforcement: link_wall, control_id: slab, low: [8.0, 0.0], high: [10.0, 7.0], wall: {type: solid_wall, reconstruction: grad, thermal: adiabatic}}"
"""Three solid columns, ``x`` cells 8 to 10, across the box (unit cells: lengths are
cells)."""


def ramp_stencil(scheme: str):
    """The stencil of the ``x`` faces of a gas whose density grows ``0.05`` a cell along
    ``x``, at rest, with the populations of its equilibrium: ``rho(x)`` of the cell of
    index ``i`` is ``1 + 0.05 i``."""
    run_cfg = compose_case(
        "testing/finite_volume_2d_uniform",
        [
            f"case.discretization.spatial.grid=[{NX},{NY}]",
            f"case.discretization.spatial.length=[{float(NX)},{float(NY)}]",
            f"++case.obstacles=[{SLAB}]",
            "case.solver.transport.reconstruction.muscl=true",
            f"++case.solver.transport.reconstruction.scheme={scheme}",
        ],
    )
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    fields = initial_fields(run_cfg, solver)
    prepare_trial_dt(solver, fields)
    density = (1.0 + 0.05 * torch.arange(NX, dtype=torch.float64)).view(1, 1, NX, 1)
    density = density.expand(1, 1, NX, NY).to(fields.observables["density"])
    observables = {
        "density": density,
        "velocity": torch.zeros_like(fields.observables["velocity"]),
        "temperature": torch.ones_like(fields.observables["temperature"]),
    }
    fields.observables.update(observables)
    bar_plus = solver.kinetics.equilibrium_populations(observables)
    return face_stencil(solver, 0, fields, bar_plus=bar_plus)


def rho_at(node, face: int) -> float:
    """The density of the stencil state *node* at *face* of the ``x`` faces, in one
    row."""
    return float(node.observables["density"][0, 0, 3, face])


def rho_of_cell(i: int) -> float:
    return 1.0 + 0.05 * i


@pytest.mark.parametrize("scheme", ["van_leer", "teno5"])
def test_the_solid_side_of_a_wall_face_is_the_reflection_of_its_fluid_side(
    scheme: str,
) -> None:
    """The face between the fluid cell 7 and the solid cell 8: the cell 8 is the reflection of
    7, and, as far as the stencil reads, 9 of 6 and 10 of 5."""
    stencil = ramp_stencil(scheme)

    assert rho_at(stencil.left.cell, 8) == pytest.approx(rho_of_cell(7))
    assert rho_at(stencil.right.cell, 8) == pytest.approx(rho_of_cell(7))
    assert rho_at(stencil.halos_left[0], 8) == pytest.approx(rho_of_cell(6))
    assert rho_at(stencil.halos_right[0], 8) == pytest.approx(rho_of_cell(6))
    if scheme == "teno5":
        assert rho_at(stencil.halos_left[1], 8) == pytest.approx(rho_of_cell(5))
        assert rho_at(stencil.halos_right[1], 8) == pytest.approx(rho_of_cell(5))


@pytest.mark.parametrize("scheme", ["van_leer", "teno5"])
def test_the_wall_on_the_other_side_of_the_slab_reflects_the_far_fluid(
    scheme: str,
) -> None:
    """The face between the solid cell 10 and the fluid cell 11: the cell 10 is the
    reflection of 11, 9 of 12 and 8 of 13."""
    stencil = ramp_stencil(scheme)

    assert rho_at(stencil.left.cell, 11) == pytest.approx(rho_of_cell(11))
    assert rho_at(stencil.right.cell, 11) == pytest.approx(rho_of_cell(11))
    assert rho_at(stencil.halos_left[0], 11) == pytest.approx(rho_of_cell(12))
    assert rho_at(stencil.halos_right[0], 11) == pytest.approx(rho_of_cell(12))
    if scheme == "teno5":
        assert rho_at(stencil.halos_left[1], 11) == pytest.approx(rho_of_cell(13))
        assert rho_at(stencil.halos_right[1], 11) == pytest.approx(rho_of_cell(13))


def test_a_face_of_the_gas_far_from_the_wall_reads_its_own_cells() -> None:
    stencil = ramp_stencil("teno5")

    cells = (
        stencil.halos_left[1],
        stencil.halos_left[0],
        stencil.left.cell,
        stencil.right.cell,
        stencil.halos_right[0],
        stencil.halos_right[1],
    )
    # the face between the cells 2 and 3: the cells 0 to 5
    for offset, node in enumerate(cells):
        assert rho_at(node, 3) == pytest.approx(rho_of_cell(offset))


def test_the_stencil_of_a_fifth_order_scheme_reads_two_cells_beyond_each_side() -> None:
    stencil = ramp_stencil("teno5")

    assert len(stencil.halos_left) == 2
    assert len(stencil.halos_right) == 2
    assert all(len(axis) == 2 for axis in stencil.left.tangent_minus)
    assert all(len(axis) == 2 for axis in stencil.right.tangent_plus)
