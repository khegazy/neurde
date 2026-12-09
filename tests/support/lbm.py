# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Boundary and solver internals for LBM tests, and the solvers that reach them.

A domain face no shipped case authors (convective outflow, pressure outlet, Robin) is
composed onto the minimal compressible case with `tests.support.cases.with_face_boundary`
and read off the solver that production built, so the condition under test is bound
exactly as a run binds it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from neurde.equilibrium_closures.base_equilibrium import EquilibriumSet
from neurde.fields import Fields
from neurde.forcing.law import ForcingLaw
from neurde.obstacles.geometry import BaseObstacle
from neurde.physics_schemes.acoustic.physics import Acoustic
from neurde.runtime.distributed.layout import DomainDecomposition
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base import BaseSolver
from neurde.solver.finite_volume.boundaries.walls import GhostWalls as FiniteVolumeWalls
from neurde.solver.lbm.boundaries.base import BaseBoundary
from neurde.solver.lbm.boundaries.modifiers.face_absorbing_sponge import (
    FaceAbsorbingSponge,
)
from neurde.solver.lbm.boundaries.walls.manager import WallManager
from neurde.solver.lbm.boundaries.wrapper import BoundaryWrapper
from neurde.solver.lbm.solver import LBMSolver
from tests.support.assertions import narrow, present
from tests.support.cases import compose_case, periodic_axis_names, with_face_boundary
from tests.support.ibm import lattice_fields
from tests.support.solvers import fresh_solver_for

OPEN_X_CASE = "testing/minimal_compressible"
"""The two-population (F, G) D2Q9 case the open-face solvers are composed on."""


def face_boundary_solver(
    type: str,
    *,
    grid: tuple[int, int],
    side: str = "high",
    axis: str = "x",
    case: str = OPEN_X_CASE,
    keep_periodic: bool = True,
    domain: DomainDecomposition | None = None,
    overrides: tuple[str, ...] = (),
    variant: str | None = None,
    **params: float | str | bool,
) -> BaseSolver:
    """
    A private solver of *case* on *grid* with one *side* face of *axis* of *type*.

    *params* are the face's own settings (``face_distance=0.5``), *overrides* any other
    Hydra overrides of the case, *variant* a unit variant of the tests
    (``"SI_scaled"``); the case's other
    periodic axes stay periodic unless *keep_periodic* is false. *domain* builds on one slice
    of a decomposed grid (take `single_rank_process_group` around the call). A private build: the condition keeps history.
    """
    grid_text = str(list(grid)).replace(" ", "")
    return fresh_solver_for(
        case,
        f"case.discretization.spatial.grid={grid_text}",
        *with_face_boundary(
            case, axis, side, type, keep_periodic=keep_periodic, **params
        ),
        *overrides,
        domain=domain,
        variant=variant,
    )


def closed_box_solver(
    nx: int,
    ny: int,
    *,
    top_thermal: str,
    geometry: str = "halfway",
    case: str = OPEN_X_CASE,
) -> BaseSolver:
    """
    A private solver of *case* on an ``nx`` by ``ny`` grid closed by four halfway walls.

    The left, right and bottom walls are adiabatic; the top wall (the row ``ny - 1``, from
    column 1 to ``nx - 2``) carries *top_thermal*, the thermal part of its wall block
    (``"thermal: adiabatic, wall_flux: 1e-4"``, ``"thermal: robin, reaction_rate: 2e-3,
    equilibrium_temperature: 0.2"``). The fluid is the grid inside, ``1:nx-1`` by
    ``1:ny-1``; no domain face is authored.
    """

    def wall(low: list[int], high: list[int], thermal: str) -> str:
        return (
            f"{{kind: Box, enforcement: link_wall, low: {low}, high: {high}, "
            "wall: {type: solid_wall, momentum: stationary_noslip, "
            f"geometry: {geometry}, interior: fixed_equilibrium, "
            f"reconstruction: halfway, {thermal}}}}}"
        )

    adiabatic = "thermal: adiabatic"
    obstacles = ", ".join(
        [
            wall([0, 0], [0, ny - 1], adiabatic),
            wall([nx - 1, 0], [nx - 1, ny - 1], adiabatic),
            wall([1, 0], [nx - 2, 0], adiabatic),
            wall([1, ny - 1], [nx - 2, ny - 1], top_thermal),
        ]
    )
    return fresh_solver_for(
        case,
        f"case.discretization.spatial.grid=[{nx},{ny}]",
        "~case.boundary_conditions",
        "+case.boundary_conditions={}",
        f"+case.obstacles=[{obstacles}]",
    )


def boundary_of[B](solver: BaseSolver, kind: type[B]) -> B:
    """
    The first domain-face condition of type *kind* on *solver*, as built and bound.

    The wrapper the solver owns holds the conditions in authored order (a sponge, when
    authored, is last); a test of a single face takes the first of its type.
    """
    wrapper = kinetic_solver_of(solver).boundary_conditions
    assert isinstance(wrapper, BoundaryWrapper), "the case authors no domain face"
    for boundary in wrapper.children:
        if isinstance(boundary, kind):
            return boundary
    raise AssertionError(f"the case authors no {kind.__name__} face")


def domain_boundary(solver: BaseSolver) -> BaseBoundary:
    """The first primary domain-face condition of *solver*."""
    return boundary_of(solver, BaseBoundary)


def sponge_solver(
    faces: Sequence[tuple[str, str, int, float]],
    *,
    grid: Sequence[int],
    case: str = OPEN_X_CASE,
    domain: DomainDecomposition | None = None,
    extra: Sequence[str] = (),
    face: str = "neuman",
) -> BaseSolver:
    """
    A private solver of *case* on *grid* with an absorbing buffer on each of *faces*.

    Each face is ``(axis, side, width, sigma_max)`` on a *face* of the given type (a
    zero-gradient ``neuman`` one by default); every other axis the case closes stays
    periodic. *domain* builds on one
    slice of a decomposed grid (take `single_rank_process_group` around the call).
    """
    run_cfg = compose_case(case)
    sponge_axes = {axis for axis, _, _, _ in faces}
    periodic = [
        name for name in periodic_axis_names(run_cfg) if name not in sponge_axes
    ]
    entries: dict[str, list[str]] = {}
    for axis, side, width, sigma_max in faces:
        entries.setdefault(axis, []).append(
            f"{side}: {{type: {face}, absorbing: {{width: {width}, "
            f"sigma_max: {sigma_max}}}}}"
        )
    config = ", ".join(
        [
            *([f"Periodic: {{axes: [{', '.join(periodic)}]}}"] if periodic else []),
            *(f"{axis}: {{{', '.join(sides)}}}" for axis, sides in entries.items()),
        ]
    )
    grid_text = str(list(grid)).replace(" ", "")
    return fresh_solver_for(
        case,
        f"case.discretization.spatial.grid={grid_text}",
        "~case.boundary_conditions",
        f"+case.boundary_conditions={{{config}}}",
        *extra,
        domain=domain,
    )


def sponge_sigma(solver: BaseSolver) -> torch.Tensor:
    """
    The damping profile ``sigma`` of *solver*'s absorbing buffer, over its local grid.

    The buffer relaxes a population toward its rest value, ``f -> f - sigma (f - f_rest)``,
    so applying it to zeros and to ones gives ``sigma * f_rest`` and ``1 - sigma (1 -
    f_rest)``, and ``sigma = 1 + out_zeros - out_ones`` without knowing the rest state.
    Read from the behaviour, because the profile itself is internal to the buffer.
    """
    sponge = boundary_of(solver, FaceAbsorbingSponge)
    shape = tuple(solver.context.geometry.local_shape)
    solver = kinetic_solver_of(solver)
    q = solver.lattice.Q
    dtype = solver.numeric.dtype

    def applied(value: float) -> torch.Tensor:
        fields = lattice_fields(
            shape,
            velocity=[0.0] * len(shape),
            dists={
                label: torch.full((1, q, *shape), value, dtype=dtype)
                for label in solver.dist_labels
            },
        )
        return sponge(solver, fields).dists[solver.physics.populations.mass_label][0, 0]

    return 1.0 + applied(0.0) - applied(1.0)


def lbm_solver(solver: BaseSolver) -> LBMSolver:
    """The `LBMSolver` that *solver* is, built from an LBM case."""
    if not isinstance(solver, LBMSolver):
        raise TypeError(f"expected an LBMSolver, got {type(solver).__name__}")
    return solver


def acoustic_physics(solver: BaseSolver) -> Acoustic:
    """The acoustic physics of an LBM *solver* built from an acoustic case."""
    return narrow(lbm_solver(solver).physics, Acoustic)


def forcing_law_of[T: ForcingLaw[Any]](solver: BaseSolver, kind: type[T]) -> T:
    """The forcing law an LBM *solver* was built with, as the *kind* its case states."""
    return narrow(present(lbm_solver(solver).forcing_term), kind)


def bound_geometry[T: BaseObstacle](
    walls: WallManager | FiniteVolumeWalls | None, kind: type[T], index: int = 0
) -> T:
    """The geometry of the *index*-th wall obstacle of a lattice or finite-volume wall
    manager, as its *kind*."""
    return narrow(present(walls).bound_obstacles[index].geometry, kind)


def empty_equilibria(solver: BaseSolver) -> LBMSolver:
    """
    *solver* with its equilibrium models removed.

    A case always configures at least one equilibrium, so the solver's refusal to
    compute equilibria without any (a wrongly wired physics config) is reached only by
    taking them away from a built one. *solver* is mutated: build it with
    `fresh_solver_for`.
    """
    solver = lbm_solver(solver)
    solver.equilibria = EquilibriumSet()
    return solver


def rest_temperature(solver: BaseSolver) -> float:
    """The temperature an absorbing buffer rests at: the reference temperature of the
    physics, and the lattice's own where the physics has none."""
    lattice = kinetic_solver_of(solver).lattice
    assert lattice is not None
    reference = solver.context.solver_physics_parameters().tensor_by_name("temperature")
    return float(lattice.reference_temperature if reference is None else reference)


def rest_fields(
    solver: BaseSolver, grid: Sequence[int], *, density: float = 1.0
) -> Fields:
    """A lattice-unit carrier on *grid* at rest: no flow, *density* and the temperature
    that an absorbing buffer's equilibrium is taken at (`rest_temperature`)."""
    return lattice_fields(
        grid,
        velocity=[0.0] * len(grid),
        density=density,
        temperature=rest_temperature(solver),
    )


def with_rest_state(
    solver: BaseSolver, *, density: torch.Tensor, temperature: float | None = None
) -> None:
    """
    Give *solver*'s physics a rest state that varies over the grid: *density* (``(1, 1,
    *grid)``), no flow and *temperature* (the lattice's own by default).

    Every physics in the suite rests at the case's uniform state. A physics with a medium of
    its own overrides `BasePhysics.rest_observables`, and that is the one override made here, on
    the real physics the solver was built with (the class it already has, plus the method).
    """
    physics = kinetic_solver_of(solver).physics
    assert physics is not None
    if temperature is None:
        temperature = float(physics.lattice.reference_temperature)

    def rest_observables(self: object, fields: object) -> dict[str, torch.Tensor]:
        del self, fields
        return {
            "density": density,
            "velocity": torch.zeros(
                1, density.ndim - 2, *density.shape[2:], dtype=density.dtype
            ),
            "temperature": torch.full_like(density, temperature),
        }

    physics.__class__ = type(
        "WithRestState", (type(physics),), {"rest_observables": rest_observables}
    )
