# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What a cell-local equilibrium says it reads is what it reads (`BaseEquilibrium.reads`).

A run is refused when no component declares a variable an equilibrium reads, and an
equilibrium whose solve is fixed by prescribed observables is kept rather than solved again
(`fixed_by`): both are only right if the declared set is the whole set, and neither
more nor less. So every closure the conformance matrix rolls out is asked for its
equilibrium from exactly the variables it declares, and then from one fewer.
"""

from __future__ import annotations

import pytest
import torch
from neurde.solver.base.kinetic_solver import KineticSolver
from tests.contracts.test_lbm_conformance import STEPS
from tests.support.cases import compose_case
from tests.support.conformance_cells import GRID, PHYSICS, Cell, all_cells
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.lbm import lbm_solver
from tests.support.solvers import build_solver, fresh_solver_for

CELLS = [
    cell
    for cell in all_cells()
    if cell.axis == "equilibrium" and cell.id.split("/", 1)[1] in STEPS[cell.physics]
]
SHAPE = (1, 1, 4, 4)


def _observables(names: frozenset[str], dim: int) -> dict[str, torch.Tensor]:
    """A smooth state of each observable: a mass and a temperature near one, a velocity and a
    magnetic field a few percent of it."""
    generator = torch.Generator().manual_seed(11)

    def field(channels: int, scale: float, base: float) -> torch.Tensor:
        noise = torch.rand(1, channels, *SHAPE[2:], generator=generator)
        return (base + scale * noise).to(torch.float64)

    return {
        name: field(
            dim if name in ("velocity", "magnetic_field") else 1,
            0.02 if name in ("velocity", "magnetic_field") else 0.1,
            0.0 if name in ("velocity", "magnetic_field") else 1.0,
        )
        for name in names
    }


def _what_it_needs(
    solver: KineticSolver, label: str, dim: int
) -> tuple[frozenset[str], bool, frozenset[str]]:
    """The equilibrium's declared reads, whether it is finite from exactly those, and
    the ones it cannot do without (asked for one fewer, it raises a `KeyError` naming
    it)."""
    reads = solver.equilibria[label].reads

    def ask(names: frozenset[str]) -> torch.Tensor:
        return solver.equilibrium_at_observables(
            label, _observables(names, dim), context="test"
        )

    needed = set()
    for name in reads:
        try:
            ask(reads - {name})
        except KeyError as error:
            if name in str(error):
                needed.add(name)
    return reads, bool(torch.isfinite(ask(reads)).all()), frozenset(needed)


@pytest.mark.parametrize("cell", CELLS, ids=lambda cell: cell.id)
def test_an_equilibrium_reads_exactly_the_variables_it_declares(cell: Cell) -> None:
    run_cfg = compose_case(
        PHYSICS[cell.physics].case, [GRID, *cell.variants[0].overrides]
    )
    solver, _ = build_solver(run_cfg)

    reads, finite, needed = _what_it_needs(
        lbm_solver(solver),
        cell.name.split("=")[0],
        solver.context.grid.D,
    )

    assert reads
    assert finite
    assert needed == reads


@pytest.mark.parametrize("label", ["ft", "gt"])
def test_the_grad_equilibria_of_the_finite_volume_pair_read_what_they_declare(
    label: str,
) -> None:
    """On the lattice's nodes both closures read the density, the velocity and the
    temperature, which the nodes do not hold."""
    solver = fresh_solver_for("testing/finite_volume_2d_uniform")

    reads, finite, needed = _what_it_needs(
        finite_volume_solver(solver), label, solver.context.grid.D
    )

    assert reads == {"density", "velocity", "temperature"}
    assert finite
    assert needed == reads
