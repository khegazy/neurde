# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Continuum-IBM obstacles as a real LBM solver builds them from a composed case.

An obstacle is read off ``kinetic_solver_of(solver).obstacles.immersed``: the case authors the
obstacle, the solver sets it up (markers, weights, blanked region), and a test asks the
manager what production would. The base case is the stationary cylinder in a
freestream; grid, size and any ``ibm`` setting are overrides.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from neurde.config.common.discretization import resolve_discretization
from neurde.fields import Fields
from neurde.ibm import ContinuumIBMManager
from neurde.obstacles.immersed import ContinuumIBMObstacle
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base import BaseSolver
from neurde.solver.lbm.continuum_ibm_manager import LBMContinuumIBMManager
from tests.support.assertions import narrow, present
from tests.support.cases import compose_case
from tests.support.solvers import fresh_solver_for

STATIONARY_CYLINDER = "ibm/cylinder_stationary"
QUIESCENT_BOX = "testing/finite_volume_2d_uniform"


def cylinder_ibm_solver(
    *,
    grid: Sequence[int] = (32, 32),
    radius: float = 6.0,
    center: Sequence[float] | None = None,
    ibm: Sequence[str] = (),
    extra: Sequence[str] = (),
    case: str = STATIONARY_CYLINDER,
) -> BaseSolver:
    """
    A private solver for *case* (the stationary-cylinder freestream by default) on
    *grid* with its one obstacle at *radius* (centred in the box unless *center* is
    given).

    *ibm* are ``key=value`` settings of the obstacle's ``ibm`` block (``"interior=fluid"``),
    added or replaced; *extra* are further overrides of the composed run.
    """
    grid_text = str(list(grid)).replace(" ", "")
    middle = center if center is not None else [float(n) / 2 for n in grid]
    # A whole number is the cell the obstacle is centred on; anything else is a position
    # from the corner of the box, half a cell on from the cell index it is given as.
    if all(float(c) == int(c) for c in middle):
        place = (
            f"case.obstacles.0.center={{cell:{[int(c) for c in middle]}}}".replace(
                " ", ""
            ),
        )
    else:
        place = (
            "~case.obstacles.0.center",
            f"+case.obstacles.0.center={[float(c) + 0.5 for c in middle]}".replace(
                " ", ""
            ),
        )
    return fresh_solver_for(
        case,
        f"case.discretization.spatial.grid={grid_text}",
        *place,
        f"case.obstacles.0.radius={radius}",
        *(f"++case.obstacles.0.ibm.{setting}" for setting in ibm),
        *extra,
    )


def ibm_manager(solver: BaseSolver) -> ContinuumIBMManager:
    """The continuum-IBM manager of *solver*; the case must author an obstacle."""
    manager = kinetic_solver_of(solver).obstacles.immersed
    assert isinstance(manager, ContinuumIBMManager), "the case authors no IBM obstacle"
    return manager


def lbm_ibm_manager(solver: BaseSolver) -> LBMContinuumIBMManager:
    """`ibm_manager` of a lattice *solver*, with the lattice manager's own steps."""
    return narrow(ibm_manager(solver), LBMContinuumIBMManager)


def with_energy(mass: torch.Tensor) -> dict[str, torch.Tensor]:
    """Populations of a physics that carries an energy one: the mass population *mass*
    and a copy of it as the energy's (a face or wall that rebuilds both reads both)."""
    return {"F": mass, "G": mass.clone()}


def lattice_fields(
    grid: Sequence[int],
    *,
    velocity: Sequence[float],
    density: float = 1.0,
    temperature: float = 0.2,
    dists: Mapping[str, torch.Tensor] | None = None,
) -> Fields:
    """A lattice-unit carrier on *grid*: uniform *velocity*, *density* and
    *temperature*, and the populations *dists* if given (a post-stream hook reads
    them)."""
    shape = tuple(grid)
    flow = torch.zeros(1, len(shape), *shape, dtype=torch.float64)
    for axis, component in enumerate(velocity):
        flow[:, axis] = component
    return Fields.ephemeral(
        dists=dict(dists or {}),
        mesoscopic={},
        observables={
            "velocity": flow,
            "density": torch.full((1, 1, *shape), density, dtype=torch.float64),
            "temperature": torch.full((1, 1, *shape), temperature, dtype=torch.float64),
        },
        units="lattice",
    )


def varied_lattice_fields(grid: Sequence[int], *, seed: int) -> Fields:
    """A lattice-unit carrier on *grid* whose density, temperature and velocity differ
    from cell to cell (a seeded random state near rest), so that a cell read or written
    in the wrong place is not a coincidence."""
    generator = torch.Generator().manual_seed(seed)
    shape = tuple(grid)
    fields = lattice_fields(shape, velocity=[0.0] * len(shape))
    observables = fields.observables
    observables["density"] = 1.0 + 0.2 * torch.rand(
        1, 1, *shape, generator=generator, dtype=torch.float64
    )
    observables["temperature"] = 0.2 + 0.05 * torch.rand(
        1, 1, *shape, generator=generator, dtype=torch.float64
    )
    observables["velocity"] = 0.1 * torch.randn(
        1, len(shape), *shape, generator=generator, dtype=torch.float64
    )
    return fields


def solid_mask(
    manager: ContinuumIBMManager, obstacle: ContinuumIBMObstacle
) -> torch.Tensor:
    """
    The full solid mask (``r <= R``, inclusive box) of *obstacle* on its grid.

    The mask a blanked interior is held over. Where the obstacle sits on the grid (the
    case's ``center`` is the tensor index) is what a placement test pins, so it is read
    here.
    """
    return obstacle.geometry.mask


def quiescent_cylinder_solver(
    grid: int,
    *,
    interior: str,
    thermal: str = "none",
    radius: float = 4.0,
) -> BaseSolver:
    """
    A private periodic finite-volume box of *grid* x *grid* cells holding one stationary
    cylinder.

    The cylinder is centred, *radius* cells across (the obstacle is authored in the box's
    length units, a cell being its ``resolution``), authored on the box case as a
    continuum-IBM obstacle with a
    direct-forcing surface Peskin discretization (the obstacle the case's IBM block would
    state), its *interior* and *thermal* coupling as given; the box has nothing to move
    the gas, so a mechanism that disturbs it is the one under test. The blanked
    reservoir takes density and temperature 1 from the case's empty reference.
    """
    cell = present(
        resolve_discretization(
            compose_case(QUIESCENT_BOX).case.discretization
        ).spatial.resolution
    )
    centre = grid // 2 * cell
    obstacle = (
        "{kind: Cylinder, enforcement: continuum_ibm, control_id: body, "
        f"center: [{centre}, {centre}], radius: {radius * cell}, "
        "ibm: {delta: peskin_4, "
        f"interior: {interior}, thermal: {thermal}, "
        "stiffness: 1.0, marker_spacing: 1.0}}"
    )
    return fresh_solver_for(
        QUIESCENT_BOX,
        f"case.discretization.spatial.grid=[{grid},{grid}]",
        "case.solver.cfl=0.1",
        f"+case.obstacles=[{obstacle}]",
    )
