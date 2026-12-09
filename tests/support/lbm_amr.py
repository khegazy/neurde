# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""A coarse lattice Boltzmann level, its refined slab and a uniform fine reference, for
the AMR tests."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from neurde.fields import Fields
from neurde.grid.patch import Patch
from neurde.grid.transfer import restrict
from neurde.solver.lbm.amr.hierarchy import LbmHierarchy
from neurde.solver.lbm.solver import LBMSolver
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.lbm import lbm_solver
from tests.support.solvers import fresh_solver_for

CASE = "testing/minimal_weakly"
"""A periodic weakly compressible box seeded with a single-mode Taylor-Green shear, on
D2Q9."""
BOX = 32
"""Coarse cells per side."""
CELL = 0.01
STEP = 0.002
"""The coarse cell and step, in the scaled SI system of the unit tests."""
LENGTH = BOX * CELL
PATCH = Patch(lo=(8, 0), hi=(24, BOX), ratio=2, ghost=2, through=(1,))
"""A slab of the middle half of the box, spanning it along the second axis."""
STEPS = 30


def overrides(
    cells: tuple[int, ...],
    cell: float,
    step: float,
    *,
    reynolds: float = 100.0,
    collision: str = "bgk",
    sigma: float | None = None,
) -> tuple[str, ...]:
    """A level of the box on *cells* of the size *cell* and step *step*: the same fluid
    on every one, a Reynolds number measured on the coarse box's length, under
    *collision* (the hybrid recursive regularized one takes a weight *sigma*)."""
    return (
        "++case.units.system=SI",
        "++case.units.characteristic_scales.density=1.2",
        "++case.units.characteristic_scales.temperature=300.0",
        f"collision@case.collision={collision}",
        *(() if sigma is None else (f"++case.collision.sigma={sigma}",)),
        "++case.collision.stabilizer=null",
        f"++case.physics.parameters.reynolds={reynolds}",
        f"++case.physics.parameters.reference.length={LENGTH}",
        f"++case.discretization.spatial={{grid: {list(cells)}, resolution: {cell}}}",
        f"++case.discretization.temporal={{grid: {STEPS}, resolution: {step}}}",
    )


@dataclass
class Levels:
    coarse: LBMSolver
    fine: LBMSolver
    reference: LBMSolver
    coarse_fields: Fields
    fine_fields: Fields
    reference_fields: Fields
    patch: Patch
    _hierarchy: LbmHierarchy | None = None

    @property
    def hierarchy(self) -> LbmHierarchy:
        """The levels joined, built on first use (a patch the solvers cannot run is
        refused there)."""
        if self._hierarchy is None:
            self._hierarchy = LbmHierarchy(self.coarse, self.fine, self.patch)
        return self._hierarchy


def refreshed(solver: LBMSolver, fields: Fields) -> Fields:
    solver.compute_observables(fields)
    solver.compute_equilibrium_populations(fields)
    return fields


def lbm_levels(
    patch: Patch = PATCH,
    *,
    reynolds: float = 100.0,
    collision: str = "bgk",
    sigma: float | None = None,
) -> Levels:
    """
    The coarse box, the slab solver on the padded patch, and the uniform fine box, all
    of one fluid and one collision; the coarse level and the slab start from the
    reference's populations.

    The reference starts on the equilibrium: the non-equilibrium
    part of a consistent start belongs to the step of the level that found it, and the
    coarse level would take the part of the fine one.
    """
    ratio = patch.ratio
    cell = CELL / ratio
    step = STEP / ratio
    fluid = {"reynolds": reynolds, "collision": collision, "sigma": sigma}
    runs = {
        "coarse": overrides((BOX, BOX), CELL, STEP, **fluid),
        "fine": overrides(patch.shape, cell, step, **fluid),
        "reference": overrides((BOX * ratio, BOX * ratio), cell, step, **fluid),
    }
    solvers = {
        name: lbm_solver(fresh_solver_for(CASE, *ov)) for name, ov in runs.items()
    }
    fields = {
        name: initial_fields(
            compose_case(CASE, runs[name]), solvers[name], equilibrium=True
        )
        for name in runs
    }
    with torch.no_grad():
        reference = fields["reference"]
        cut = (
            slice(None),
            slice(None),
            *(
                slice(
                    ratio * low - patch.ghost_cells(axis),
                    ratio * high + patch.ghost_cells(axis),
                )
                for axis, (low, high) in enumerate(zip(patch.lo, patch.hi, strict=True))
            ),
        )
        for label in solvers["coarse"].dist_labels:
            fields["coarse"].dists[label] = restrict(reference.dists[label], ratio, 2)
            fields["fine"].dists[label] = reference.dists[label][cut].clone()
        for name in ("coarse", "fine"):
            refreshed(solvers[name], fields[name])
    return Levels(
        coarse=solvers["coarse"],
        fine=solvers["fine"],
        reference=solvers["reference"],
        coarse_fields=fields["coarse"],
        fine_fields=fields["fine"],
        reference_fields=reference,
        patch=patch,
    )


def conserved_totals(built: Levels, coarse: Fields, fine: Fields) -> torch.Tensor:
    """The mass and the two momenta of the composite grid: the populations summed over their
    links (and weighted by the link for the momenta)."""
    links = built.hierarchy.links.to(coarse.dists["F"].dtype)
    totals = []
    for weight in (None, links[:, 0], links[:, 1]):

        def moment(carrier: Fields) -> torch.Tensor:
            populations = carrier.dists["F"]
            if weight is not None:
                populations = populations * weight.reshape(1, -1, 1, 1)
            return populations.sum(dim=1, keepdim=True)

        totals.append(
            built.hierarchy.composite_integral(moment(coarse), moment(fine)).reshape(())
        )
    return torch.stack(totals)
