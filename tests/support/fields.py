# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Initial fields of a case: its own initializer, or a uniform state.

A test steps from what the case would start from, not from a hand-copied IC: the
case's ``simulations/<group>/initialize.py`` runs against the built solver exactly as a
simulation runs it (the BC staged on the solver included).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from neurde.config.run_models import NeurdeRunConfig
from neurde.fields import Fields
from neurde.initialization.context import InitializeContext
from neurde.initialization.primitives import field_axes
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base import BaseSolver
from neurde.solver.lbm.collisions.common.base_stabilizer import BaseStabilizer
from neurde.utils.tensor import dtype_tiny
from tests.support.cases import load_case_initialize
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import solver_default_dtype, solver_for


def initial_fields(
    run_cfg: NeurdeRunConfig, solver: BaseSolver, *, equilibrium: bool = False
) -> Fields:
    """
    The carrier the case's own ``initialize`` paints on *solver* (a lattice or a finite-
    volume one), seeded as a rollout seeds it: the consistent populations, or the
    analytic ones when the initializer registers a corrector. *equilibrium* leaves the
    equilibrium of the observables instead, for a test that checks the seed itself.

    *run_cfg* is the composed run *solver* was built from. The domain boundary is staged on
    the solver as a side effect (it is what the case asked for), so a solver built
    with `solver_for` may be read from afterwards but a test that steps takes
    `fresh_solver_for`.
    """
    with solver_default_dtype(solver):
        solver = kinetic_solver_of(solver)
        initial = load_case_initialize(run_cfg)(
            solver, InitializeContext.from_run(run_cfg)
        )
        # What a rollout does with an observable-only initial condition.
        return solver.seed_populations_from_observables(
            initial.fields,
            population_corrector=initial.population_corrector,
            settle=not equilibrium,
        )


def field_axes_from_mesh_primitives(
    density: torch.Tensor,
    velocity: torch.Tensor,
    pressure: torch.Tensor,
    *,
    mass: str,
    spatial_ndim: int,
    velocity_components: int,
    R_specific: float = 1.0,
) -> dict[str, torch.Tensor]:
    """
    Mesh ``(rho, u, p)`` → live *mass* (the physics' ``density``) / ``velocity`` /
    ``temperature``.

    Inverts the physics EOS ``p = R_specific rho T`` as
    ``T = p / (R_specific rho)``, then :func:`field_axes`.
    """
    temperature = pressure / (
        R_specific * torch.clamp(density, min=dtype_tiny(density))
    )
    return field_axes(
        {mass: density, "velocity": velocity, "temperature": temperature},
        spatial_ndim=spatial_ndim,
        velocity_components=velocity_components,
    )


def uniform_fields(solver: BaseSolver) -> Fields:
    """
    Equilibrium populations of a uniform ``rho = 1, u = 0, p = 1`` state on *solver*'s
    grid.

    The state at rest that no flux moves: for a test that asks what a mechanism does to
    a state with nothing to do. Unlike `initial_fields` it does not stage the domain
    boundary, so it serves kernels and transforms rather than a stepping solver.
    """
    solver = finite_volume_solver(solver)
    shape = solver.context.grid.counts
    device, dtype = solver.numeric.device, solver.numeric.dtype
    observables = field_axes_from_mesh_primitives(
        torch.ones(shape, device=device, dtype=dtype),
        torch.zeros(shape, device=device, dtype=dtype),
        torch.ones(shape, device=device, dtype=dtype),
        mass=solver.kinetics.populations.mass_observable,
        spatial_ndim=int(solver.context.grid.D),
        velocity_components=int(solver.lattice.D),
        R_specific=float(solver.physics.physics_parameters.R_specific),
    )
    return solver.seed_populations_from_observables(
        solver.initialize_from_primitives(observables), settle=False
    )


def rest_box_fields(run_cfg: NeurdeRunConfig, solver: BaseSolver) -> Fields:
    """
    A finite-volume solver *solver*'s grid at rest with unit mass, as observables only (the rollout seeds the
    populations).

    The boundary is staged as `initial_fields` does. The frame temperature is the
    physics' own at that mass (the fluid's uniform one; ``g h / 2`` for shallow water),
    so the box is in equilibrium and nothing but a source can move it.
    """
    solver = finite_volume_solver(solver)
    start = initial_fields(run_cfg, solver).observables
    mass = solver.kinetics.populations.mass_observable
    ones = torch.ones_like(start[mass])
    assert solver.physics is not None
    temperature = solver.physics.get_frame_temperature({**start, mass: ones}).mean()
    with solver_default_dtype(solver):
        return solver.initialize_from_primitives(
            {
                mass: ones,
                "velocity": torch.zeros_like(start["velocity"]),
                "temperature": ones * temperature,
            }
        )


def uniform_lbm_fields(
    solver: BaseSolver,
    *,
    density: float = 1.0,
    temperature: float | None = None,
    velocity: float = 0.0,
) -> Fields:
    """
    A carrier on an LBM *solver*'s grid at one uniform state, populations seeded from
    it.

    ``density``, ``velocity`` (every component) and, for a thermal physics, ``temperature``
    in lattice units; the populations are their equilibrium, which a uniform state keeps
    (``settle=False``: the iteration would only find the same populations, and a slab
    that is one rank of a decomposed domain cannot step on its own). The state
    that no stream or collision moves, for a test that asks what a mechanism does to a
    flow with nothing else going on.
    """
    solver = kinetic_solver_of(solver)
    shape = tuple(solver.context.geometry.local_shape)
    dtype = solver.numeric.dtype
    observables = {
        "density": torch.full((1, 1, *shape), density, dtype=dtype),
        "velocity": torch.full((1, len(shape), *shape), velocity, dtype=dtype),
    }
    if temperature is not None:
        observables["temperature"] = torch.full(
            (1, 1, *shape), temperature, dtype=dtype
        )
    with torch.no_grad():
        fields = solver.make_fields(
            observables=solver.to_solver_units(observables), units="lattice"
        )
        return solver.seed_populations_from_observables(fields, settle=False)


def observable_fields(**observables: torch.Tensor) -> Fields:
    """A carrier holding just the named observables (no populations, no clock)."""
    return Fields.build(catalog=None, dists={}, mesoscopic={}, observables=observables)


def linear_ramp_field(grid: Sequence[int]) -> torch.Tensor:
    """
    A smooth two-component field on a 2-D *grid*, shaped ``(1, 2, nx, ny)``.

    Component 0 is linear in ``x`` and ``y``; component 1 adds a bilinear ``x * y``
    term, so the field has a non-trivial divergence and curl everywhere and no
    symmetry a stencil could hide behind. The state a differential-operator test feeds
    a stencil to compare two ways of evaluating it (whole domain, decomposed).
    """
    if len(grid) != 2:
        raise ValueError(
            f"linear_ramp_field is two-dimensional, got grid {tuple(grid)}"
        )
    nx, ny = (int(n) for n in grid)
    x = torch.arange(nx, dtype=torch.float64).view(nx, 1)
    y = torch.arange(ny, dtype=torch.float64).view(1, ny)
    field = torch.zeros((1, 2, nx, ny), dtype=torch.float64)
    field[:, 0] = 0.3 * x + 0.1 * y
    field[:, 1] = 0.2 * x - 0.05 * y + 0.01 * x * y
    return field


def flow_observables() -> dict[str, torch.Tensor]:
    """A smooth, slightly non-uniform 2x2 compressible flow state (lattice units)."""
    density = torch.tensor([[[[1.0, 1.05], [0.98, 1.02]]]], dtype=torch.float64)
    velocity = torch.tensor(
        [[[[0.00, 0.04], [-0.02, 0.01]], [[0.03, -0.01], [0.02, -0.03]]]],
        dtype=torch.float64,
    )
    return {
        "density": density,
        "velocity": velocity,
        "temperature": torch.full_like(density, 1.0 / 3.0),
    }


def lattice_carrier(
    observables: dict[str, torch.Tensor],
    dists: dict[str, torch.Tensor] | None = None,
    mesoscopic: dict[str, torch.Tensor] | None = None,
) -> Fields:
    """A lattice-unit carrier holding *observables* and, optionally, populations and
    mesoscopic fields (the ``time_scale`` a collision reads)."""
    return Fields.build(
        catalog=None,
        dists=dists or {},
        mesoscopic=mesoscopic or {},
        observables=observables,
        units="lattice",
        normalization_type="none",
    )


def nonequilibrium_carrier(
    grid: tuple[int, int] = (4, 4), *, perturbation: float = 0.01
) -> Fields:
    """
    A real isothermal D2Q9 carrier on *grid*: ``F`` is ``Feq`` of a smooth flow,
    relatively perturbed by *perturbation* along a deterministic ramp so it is off
    equilibrium.

    The populations come from the LBM solver's own seeding (`uniform_lbm_fields`);
    only ``F`` is moved, so ``F`` stays positive and ``Feq`` is the model's reference.
    """
    solver = solver_for(
        "testing/minimal_stabilizer",
        f"case.discretization.spatial.grid=[{grid[0]},{grid[1]}]",
    )
    seeded = uniform_lbm_fields(solver, velocity=0.02, temperature=1.0 / 3.0)
    feq = seeded.dists["Feq"]
    ramp = torch.linspace(-1.0, 1.0, feq.numel(), dtype=feq.dtype).view_as(feq)
    return lattice_carrier(
        {
            "density": seeded.observables["density"],
            "velocity": seeded.observables["velocity"],
        },
        {"F": feq * (1.0 + perturbation * ramp), "Feq": feq.clone()},
    )


def predicted_scale(
    model: BaseStabilizer[Any], grid: tuple[int, int] = (4, 4)
) -> tuple[Fields, torch.Tensor]:
    """
    One forward of *model* over a fresh `nonequilibrium_carrier` on *grid*.

    Returns the carrier the model wrote on and the ``stability_scale`` it left there.
    """
    fields = nonequilibrium_carrier(grid)
    model(fields)
    return fields, fields.mesoscopic["stability_scale"]
