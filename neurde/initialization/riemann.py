# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The Riemann problem, painted for any compressible family.

The problem is the ``initial_conditions`` of the case
(:class:`~neurde.config.components.riemann.RiemannIC`). This file turns it into the
fields of a finite-volume solver or a lattice (LBM) solver.

Seven ``initialize.py`` files of case groups import it, and `neurde.public` lists
`paint_riemann`. One painter serves all of them, so it is not part of any one group.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from functools import partial

import torch

from neurde.config.components.riemann import RiemannIC, RiemannState
from neurde.fields import Fields
from neurde.grid import SpatialGrid
from neurde.initialization.context import InitializeContext
from neurde.initialization.primitives import paint_observables
from neurde.physics_schemes.compressible_fluids.parameters import (
    CompressibleFluidsPhysicsParameters,
)
from neurde.solver.base import KineticSolver
from neurde.solver.finite_volume.solver import FiniteVolumeSolver
from neurde.solver.lbm.solver import LBMSolver
from neurde.utils.tensor import dtype_eps


def paint_riemann(
    solver: KineticSolver, ctx: InitializeContext, ic: RiemannIC
) -> Fields:
    """
    Paint the Riemann problem on the grid of a solver, whichever family steps it.

    Args:
        solver: A `FiniteVolumeSolver` or an `LBMSolver`.
        ctx: The initialize context of the case.
        ic: The Riemann problem.

    Returns:
        The fields of the initial state.

    Raises:
        TypeError: If *solver* is neither a `FiniteVolumeSolver` nor an `LBMSolver`.
    """
    if isinstance(solver, FiniteVolumeSolver):
        return _paint_finite_volume(solver, ctx, ic)
    if isinstance(solver, LBMSolver):
        return _paint_lattice(solver, ctx, ic)
    raise TypeError(f"no Riemann initial state for {type(solver).__name__}")


def left_fraction(
    distance: torch.Tensor, widths: Sequence[float], normal: Sequence[float]
) -> torch.Tensor:
    """
    Return the exact fraction of each cell on the negative side of a plane.

    The cell is a box, and the plane cuts it. The fraction is the distribution function
    of ``sum_a |n_a| dx_a u_a`` for independent uniform ``u_a`` on [0, 1]. It is
    ``(1 / d! prod a_a) sum_k (-1)^|k| (c - a . k)_+^d`` with
    ``c = sum(a) / 2 - distance``. The sum runs over the axes that the plane is not
    parallel to. An axis that the plane is parallel to does not change the fraction. The
    cutoff is ``sqrt(eps)`` of the largest span. It drops such an axis before its
    near-zero width makes the sum cancel. There, the roundoff of the sum, ``eps`` over
    the ratio, equals the fraction that an axis of that ratio changes.

    Args:
        distance: ``n . (x - x0)`` at the cell centres, where ``n`` is *normal*.
        widths: The cell size along each axis.
        normal: The unit normal of the plane, one component per axis.

    Returns:
        The fraction of each cell on the negative side, between 0 and 1, shaped like
        ``distance``.
    """
    spans = [abs(n) * w for n, w in zip(normal, widths, strict=True)]
    active = [
        span for span in spans if span > math.sqrt(dtype_eps(distance)) * max(spans)
    ]
    order = len(active)
    reach = 0.5 * sum(active) - distance
    total = torch.zeros_like(distance)
    for corner in itertools.product((0, 1), repeat=order):
        shift = sum(span for span, on in zip(active, corner, strict=True) if on)
        total = total + (-1) ** sum(corner) * (reach - shift).clamp_min(0.0) ** order
    cut = (total / (math.factorial(order) * math.prod(active))).clamp(0.0, 1.0)
    # A cell the plane does not reach is entirely one state's: the sum above only agrees
    # with that to its roundoff, which would put it in the far field of a shock tube.
    cut = torch.where(reach >= sum(active), torch.ones_like(cut), cut)
    return torch.where(reach <= 0.0, torch.zeros_like(cut), cut)


def cut_observables(
    ic: RiemannIC,
    grid: SpatialGrid,
    gamma: float,
    gas_constant: float,
    *coordinates: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """
    Return the observables of a Riemann problem whose plane cuts the mesh.

    The observables are ``density``, ``velocity`` and ``pressure``. Each cell holds the share
    of either state that the plane leaves in it, as the cell average of the conserved
    variables from :func:`left_fraction`. A front that is not aligned with the mesh is
    then not a staircase of whole cells.

    Args:
        ic: The Riemann problem.
        grid: The grid of the run.
        gamma: The specific heat ratio.
        gas_constant: The specific gas constant ``R``.
        *coordinates: The cell centres of each axis, as
            :func:`~neurde.initialization.primitives.paint_observables` hands them over.

    Returns:
        A dict with ``density``, ``velocity`` (last axis the components) and
        ``pressure``.
    """
    dim = len(coordinates)
    normal, boost = ic.direction(dim), ic.boost_velocity(dim)
    mesh = torch.meshgrid(*coordinates, indexing="ij")
    distance = torch.zeros_like(mesh[0])
    for a in range(dim):
        distance = distance + normal[a] * (mesh[a] - ic.interface * grid.lengths[a])
    left = left_fraction(distance, grid.spacings, normal)

    def conserved(state: RiemannState) -> tuple[torch.Tensor | float, ...]:
        velocity = [state.velocity * normal[a] + boost[a] for a in range(dim)]
        kinetic = 0.5 * state.density * sum(v * v for v in velocity)
        energy = state.pressure_with(gas_constant) / (gamma - 1.0) + kinetic
        return (state.density, *(state.density * v for v in velocity), energy)

    density, *momentum, energy = (
        left * low + (1.0 - left) * high
        for low, high in zip(conserved(ic.left), conserved(ic.right), strict=True)
    )
    velocity = [m / density for m in momentum]
    kinetic = 0.5 * density * sum(v * v for v in velocity)
    return {
        "density": density,
        "velocity": torch.stack(velocity, dim=-1),
        "pressure": (gamma - 1.0) * (energy - kinetic),
    }


def _paint_finite_volume(
    solver: FiniteVolumeSolver, ctx: InitializeContext, ic: RiemannIC
) -> Fields:
    physics = solver.context.physics_parameters_as(
        CompressibleFluidsPhysicsParameters, reader="a Riemann initial state"
    )
    gas_constant = float(physics.R_specific)
    if not ic.on_the_first_axis:
        cut = partial(
            cut_observables,
            ic,
            solver.context.grid,
            float(physics.specific_heat_ratio),
            gas_constant,
        )
        return paint_observables(solver, ctx, cut)
    length = solver.context.grid.lengths[0]
    problem = ic.problem(gas_constant, x0=ic.interface * length)
    dim = solver.context.grid.physical_dimension

    def observables(*coordinates: torch.Tensor) -> dict[str, torch.Tensor]:
        axis_0 = (
            coordinates[0]
            if dim == 1
            else torch.meshgrid(*coordinates, indexing="ij")[0]
        )
        left = axis_0 < problem["x0"]

        def side(left_value: float, right_value: float) -> torch.Tensor:
            return torch.where(
                left,
                torch.full_like(axis_0, left_value),
                torch.full_like(axis_0, right_value),
            )

        rest = torch.zeros_like(axis_0)
        return {
            "density": side(problem["rhoL"], problem["rhoR"]),
            "velocity": torch.stack(
                (side(problem["uL"], problem["uR"]), *([rest] * (dim - 1))), dim=-1
            ),
            "pressure": side(problem["pL"], problem["pR"]),
        }

    return paint_observables(solver, ctx, observables)


def _paint_lattice(solver: LBMSolver, ctx: InitializeContext, ic: RiemannIC) -> Fields:
    gas_constant = float(
        solver.context.physics_parameters_as(
            CompressibleFluidsPhysicsParameters,
            reader="a Riemann initial state",
            case_units=True,
        ).R_specific
    )
    if not ic.on_the_first_axis:
        raise ValueError(
            "a lattice shock tube is separated along the first axis, at rest"
        )
    length = solver.context.grid.lengths[0]

    def observables(*coordinates: torch.Tensor) -> dict[str, torch.Tensor]:
        shape = tuple(c.numel() for c in coordinates)
        left = (coordinates[0] < ic.interface * length).view(
            -1, *([1] * (len(shape) - 1))
        )

        def side(left_value: float, right_value: float) -> torch.Tensor:
            return torch.where(left, left_value, right_value).expand(shape)

        speed = side(ic.left.velocity, ic.right.velocity)
        return {
            "density": side(ic.left.density, ic.right.density),
            "velocity": torch.stack(
                (speed, *([torch.zeros_like(speed)] * (len(shape) - 1))), dim=-1
            ),
            "temperature": side(
                ic.left.temperature_with(gas_constant),
                ic.right.temperature_with(gas_constant),
            ),
        }

    return paint_observables(solver, ctx, observables)


__all__ = ["cut_observables", "left_fraction", "paint_riemann"]
