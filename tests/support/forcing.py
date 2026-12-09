# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Forcing laws as a real LBM solver builds them from a composed case.

A law is read off ``kinetic_solver_of(solver).forcing_term`` of a periodic weakly compressible
BGK run on a small grid: D2Q9 for two spatial axes, D3Q27 for three. The law the case
authors is dropped and the one a test states is added, so what a test measures is the
law as production wires it (context, physics, grid, owned window), not a stand-in.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, overload

import torch
from neurde.forcing import ForcingLaw
from neurde.physics_schemes.base.moment_source import half_step
from neurde.runtime.distributed.layout import DomainDecomposition
from neurde.solver.base import BaseSolver
from tests.support.assertions import narrow
from tests.support.solvers import fresh_solver_for, solver_for

_CASE_2D = "testing/control_forcing_ramp"
_CASE_3D = "homogeneous_isotropic_turbulence/Re-1k_Ma-1en1_linear_forced_3d"

LINEAR = "{type: linear, rate: 0.25}"
"""A constant-rate linear law, the cheapest one to build."""

RANDOM_MODES = (
    "{type: random_modes, seed: 1729, correlation_time: 0.7, variance: 0.04, "
    "maximum_mode: 2.0}"
)
"""The random-modes law with the settings its tests share."""

ENTROPIC_EQUILIBRIUM = "++case.equilibrium_closure.F=entropic"
"""KBC's entropic scalar products divide by a positive equilibrium."""
KBC_STABILIZER = (
    "++case.collision.stabilizer=null",
    "++case.collision.stabilizer={type: kbc}",
)
COLLISIONS = {
    "bgk": (),
    "entropic_bgk": (
        "collision@case.collision=entropic_bgk",
        "++case.collision.stabilizer=null",
        "++case.collision.stabilizer={type: entropic, max_iterations: 50, "
        "input_dists: [F, Feq]}",
    ),
    "mrt": ("collision@case.collision=mrt",),
    "regularized": ("collision@case.collision=regularized",),
    "recursive_regularized": ("collision@case.collision=recursive_regularized",),
    "kbc": (ENTROPIC_EQUILIBRIUM, "collision@case.collision=kbc", *KBC_STABILIZER),
    "kbc_central": (
        ENTROPIC_EQUILIBRIUM,
        "collision@case.collision=kbc_central",
        *KBC_STABILIZER,
    ),
}
"""The overrides that swap each LBM collision, and the stabilizer it reads, onto a
weakly compressible case: what a force is checked against, collision by collision."""


def forcing_solver(
    forcing: str,
    *,
    grid: Sequence[int] = (8, 8),
    precision: str = "float64",
    domain: DomainDecomposition | None = None,
    fresh: bool = False,
    extra: Sequence[str] = (),
) -> BaseSolver:
    """
    A weakly compressible BGK solver on *grid* forced by *forcing*.

    *forcing* is the law as Hydra writes a mapping (``"{type: linear, rate: 0.25}"``).
    The grid's rank picks the lattice (2 -> D2Q9, 3 -> D3Q27). *domain* builds on one
    slice of a decomposed grid, which needs `single_rank_process_group` around the call
    and a private build (*fresh* is implied). Take *fresh* for a test that steps the
    solver or keeps the law's carry; the default build is shared and read-only.
    """
    case = _CASE_3D if len(grid) == 3 else _CASE_2D
    overrides = (
        *(("~case.runtime_control",) if len(grid) == 2 else ()),
        # A few cells at Re 1000 leave BGK below its stable time scale, and the startup
        # check then works out the grid that would hold (a minute on D3Q27).
        *(("case.physics.parameters.reynolds=100",) if len(grid) == 3 else ()),
        "~case.physics.forcing_term",
        f"+case.physics.forcing_term={forcing}",
        f"case.discretization.spatial.grid={list(grid)}".replace(" ", ""),
        f"precision.dtype={precision}",
        *extra,
    )
    if fresh or domain is not None:
        return fresh_solver_for(case, *overrides, domain=domain)
    return solver_for(case, *overrides)


@overload
def forcing_law(
    forcing: str,
    *,
    grid: Sequence[int] = (8, 8),
    precision: str = "float64",
    domain: DomainDecomposition | None = None,
    fresh: bool = False,
    extra: Sequence[str] = (),
) -> ForcingLaw[Any]: ...


@overload
def forcing_law[T: ForcingLaw[Any]](
    forcing: str,
    *,
    grid: Sequence[int] = (8, 8),
    precision: str = "float64",
    domain: DomainDecomposition | None = None,
    fresh: bool = False,
    extra: Sequence[str] = (),
    kind: type[T],
) -> T: ...


def forcing_law(
    forcing: str,
    *,
    grid: Sequence[int] = (8, 8),
    precision: str = "float64",
    domain: DomainDecomposition | None = None,
    fresh: bool = False,
    extra: Sequence[str] = (),
    kind: type[ForcingLaw[Any]] = ForcingLaw,
) -> ForcingLaw[Any]:
    """The law *forcing* names, as the solver of `forcing_solver` holds it, and as a
    *kind* when the test needs the law's own members."""
    law = forcing_solver(
        forcing,
        grid=grid,
        precision=precision,
        domain=domain,
        fresh=fresh,
        extra=extra,
    ).forcing_term
    return narrow(law, kind)


def momentum_fields(
    shape: Sequence[int],
    *,
    batch: int = 2,
    nonuniform: bool = True,
    carrier_name: str = "density",
    dtype: torch.dtype = torch.float64,
) -> dict[str, torch.Tensor]:
    """
    A deterministic ``(carrier, velocity)`` pair on spatial *shape*, as a law reads it.

    The carrier (density, or depth for shallow water by *carrier_name*) runs over
    0.71..1.39 when *nonuniform* and is 1 otherwise; the velocity is a smooth-plus-ramp
    field of both signs. Shapes are ``(batch, 1, *shape)`` and ``(batch, D, *shape)``
    with ``D = len(shape)``.
    """
    cells = math.prod(shape)
    if nonuniform:
        carrier = torch.linspace(0.71, 1.39, batch * cells, dtype=dtype).reshape(
            batch, 1, *shape
        )
    else:
        carrier = torch.ones((batch, 1, *shape), dtype=dtype)
    count = batch * len(shape) * cells
    values = torch.arange(count, dtype=dtype).reshape(batch, len(shape), *shape)
    velocity = 0.2 * torch.sin(0.37 * values) + 0.01 * values / count
    return {carrier_name: carrier, "velocity": velocity}


def half_step_velocity(
    law: ForcingLaw[Any], observables: dict[str, torch.Tensor], *, step: int = 0
) -> torch.Tensor:
    """
    The velocity an LBM step reports for the populations' own
    ``observables["velocity"]``:

    the half step of the law's source (:meth:`ForcingLaw.half_step_source`) applied the way
    the finalize applies it.
    """
    source = law.half_step_source(observables, step=step)
    assert source is not None
    name = law.momentum_carrier_name
    carrier = observables[name]
    half = half_step(
        {name: carrier, "momentum_density": carrier * observables["velocity"]},
        source,
        mass_observable=name,
        numeric=law.numeric,
    )
    return half["momentum_density"] / carrier


def favre_mean(carrier: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
    """
    The carrier-weighted spatial mean of *velocity*, shaped to broadcast against it.

    ``sum(carrier * velocity) / sum(carrier)`` per batch and component: the mean a
    linear law subtracts, stated here independently of the law's own reduction.
    """
    axes = tuple(range(2, velocity.ndim))
    mean = (carrier * velocity).sum(dim=axes) / carrier.sum(dim=axes)
    return mean.reshape(velocity.shape[0], velocity.shape[1], *([1] * len(axes)))
