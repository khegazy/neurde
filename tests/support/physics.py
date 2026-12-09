# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Lattices and physics a test builds by hand, with no case behind them.

A physics here is real: its units, its lifted physics parameters and its context are
what `build_context` makes, except that the caller states the parameters instead of
composing a run. Anything that needs a solver, a rollout or a boundary condition
composes a case instead (`tests.support.cases`, `tests.support.solvers`).
"""

from __future__ import annotations

from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any, Literal, cast

import torch
from neurde.calculators.stencil import LatticeStencil
from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.physics import PhysicsConfig
from neurde.config.components.solver import InterpolationKernelConfig, LBMSolverConfig
from neurde.config.tagged_unions import validate_physics_config
from neurde.context.numeric import Numeric
from neurde.fields import Fields
from neurde.grid import SpatialGrid
from neurde.kinetic.contracts import NodeFrame
from neurde.kinetic.populations import SolverFamily
from neurde.lattice.lattice import Lattice, get_lattice
from neurde.logging import NeurdeProcessLog
from neurde.physics_schemes.base.offsets import check_reference_offsets
from neurde.physics_schemes.base.physics import BasePhysics
from neurde.physics_schemes.registry import (
    PHYSICS_FAMILIES,
    PHYSICS_REGISTRY,
    get_physics_family,
    physics_solver_families,
)
from neurde.runtime.distributed.layout import DomainDecomposition
from neurde.solver.base.convection_reference import ConvectionReference
from neurde.solver.lbm.stream.fixed.standard import StandardStream
from neurde.units.table import Units
from tests.support.assertions import present
from tests.support.cases import physics_config_for
from tests.support.contexts import grid_config, physics_test_context
from tests.support.units import lift_physics_parameters, physics_table

_LOG = NeurdeProcessLog.null("tests.support.physics")


@contextmanager
def physics_registered_as[PhysicsT: BasePhysics[Any]](
    name: str, physics_cls: type[PhysicsT], *families: type[BasePhysics[Any]]
) -> Generator[type[PhysicsT]]:
    """
    *physics_cls* in the registry under *name* for the length of a ``with`` block: a
    subclass of a real physics that a case composing *name* then builds, and that
    `physics_for` accepts.

    Each of *families* takes the place of the class of its solver
    family (its ``solver_family``) under *name*.
    """
    original = PHYSICS_REGISTRY[name]
    taken = {
        family: PHYSICS_FAMILIES[name, family]
        for family in physics_solver_families(name)
    }
    PHYSICS_REGISTRY[name] = physics_cls
    for physics_class in families:
        PHYSICS_FAMILIES[name, physics_class.solver_family] = physics_class
    try:
        yield physics_cls
    finally:
        PHYSICS_REGISTRY[name] = original
        for solver_family, physics_class in taken.items():
            PHYSICS_FAMILIES[name, solver_family] = physics_class


def lattice(
    name: str = "D2Q9",
    *,
    dtype: torch.dtype = torch.float64,
    shifts: Sequence[float] | None = None,
    use_static_weights: bool | None = None,
    reference_temperature: float | None = None,
) -> Lattice:
    """A real velocity set on the CPU; *shifts* and the weights' kind as stated."""
    fields: dict[str, Any] = {}
    if reference_temperature is not None:
        fields["reference_temperature"] = reference_temperature
    if shifts is not None:
        fields["shifts"] = list(shifts)
    if use_static_weights is not None:
        fields["use_static_weights"] = use_static_weights
    config = LatticeConfig.model_validate({"type": name, **fields})
    return get_lattice(
        config, Numeric(dtype=dtype, device=torch.device("cpu")), logger=_LOG
    )


def lattice_stencil(
    velocity_set: Lattice, periodic_axes: frozenset[int] | None = None
) -> LatticeStencil:
    """
    The stencil of *velocity_set* on a grid that is not decomposed.

    Every axis wraps unless *periodic_axes* says which axes do.
    """
    return LatticeStencil(
        DomainDecomposition.disabled(global_grid=(1,) * velocity_set.D),
        velocity_set,
        frozenset(range(velocity_set.D)) if periodic_axes is None else periodic_axes,
    )


def gauss_hermite_lattice(dim: int) -> Lattice:
    """
    The finite-volume solver Gauss-Hermite product lattice of *dim* axes: D1Q4, D2Q16 or D3Q64.

    The D1Q4 tensor power every finite-volume transform and reconstruction is written
    against (reference temperature 1).
    """
    return lattice(f"D{dim}Q{4**dim}")


def stress_and_heat_flux_populations(
    dim: int, a2: float, a3: Sequence[float], u: float, T: float
) -> tuple[torch.Tensor, NodeFrame]:
    """``w (1 + a2 He2(c_0) / 2 + a3 He3(c_0) / 6)`` in the cell's own frame, moving at
    ``u`` along axis 0 at temperature ``T``, one cell per ``a3``: a normal-stress
    anisotropy ``a2`` and a heat flux along axis 0."""
    lat = gauss_hermite_lattice(dim)
    c, w = lat.velocities, lat.static_weights
    s = c[:, 0]
    he2 = (s**2 - 1.0) / 2.0
    he3 = (s**3 - 3.0 * s) / 6.0
    coeff = torch.as_tensor(a3, dtype=torch.float64)
    pops = w[None, :, None] * (
        1.0 + a2 * he2[None, :, None] + coeff[None, None, :] * he3[None, :, None]
    )
    velocity = torch.zeros(1, dim, len(a3), dtype=torch.float64)
    velocity[:, 0] = u
    frame = NodeFrame(
        velocity=velocity,
        temperature=torch.full((1, 1, len(a3)), T, dtype=torch.float64),
    )
    return pops, frame


def physics_for[PhysicsT: BasePhysics[Any]](
    physics_cls: type[PhysicsT],
    parameters: Mapping[str, object],
    *,
    velocity_set: Lattice | None = None,
    table: Units | None = None,
    dimension: int = 2,
    grid: Sequence[int] = (8, 8),
    initial_conditions: Mapping[str, Any] | None = None,
    logger: NeurdeProcessLog | None = None,
    config: PhysicsConfig | None = None,
    solver_family: SolverFamily = "lbm",
    **sections: Any,
) -> PhysicsT:
    """
    A physics of *physics_cls* built the way a run builds it, from *parameters*.

    Lattice units (identity scales, with the equation-of-state temperature pin the
    physics asks for) unless *table* is given; D2Q9 unless *velocity_set* is. The
    parameters are the case's own, so a physical table states physical ones. *sections*
    are the config's other blocks (``reference``); *config* is a whole physics
    config already built (and, say, closed by compose), in which case *parameters* and
    *sections* are not read.
    """
    velocity_set = velocity_set or lattice()
    if config is None:
        config = validate_physics_config(
            physics_config_for(physics_cls, parameters=dict(parameters), **sections)
        )
    authored = present(config.parameters)
    if table is None:
        table = physics_table(physics_cls, D=dimension, parameters=authored)
    scales = table.conversion.characteristic_scales
    runtime_parameters = lift_physics_parameters(
        physics_cls,
        authored,
        lattice=velocity_set,
        units=table.system,
        temperature_scale=scales["temperature"],
        dimension=dimension,
    )
    if physics_cls in PHYSICS_REGISTRY.values():
        physics_cls = cast(
            type[PhysicsT],
            get_physics_family(present(physics_cls.registered_name), solver_family),
        )
    physics = physics_cls(
        config,
        lattice=velocity_set,
        context=physics_test_context(
            physics_cls,
            runtime_parameters,
            table=table,
            grid=grid,
            dx=scales["length"],
            dt=scales["time"],
        ),
        logger=logger or _LOG,
    )
    if initial_conditions is not None:
        physics.initial_conditions = dict(initial_conditions)
    physics.update_spatial_variables(physics.context.grid)
    return physics


def finalize_observables(
    physics: BasePhysics[Any],
    dists: Mapping[str, torch.Tensor],
    *,
    forcing: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """
    The observables *physics* projects from *dists*: its step-finalize, on its own.

    The finalize is the solver's hook rather than part of the physics' public
    surface; a test of the moment projections reaches it here so that the one private
    call lives in one documented place. *forcing* are the sources on the grid the physics
    reads besides the populations (the acoustic ``q`` and ``F_src``).
    """
    fields = Fields.build(catalog=None, dists=dict(dists), forcing=dict(forcing or {}))
    physics.finalize_step_observables(fields)
    return dict(fields.observables)


def enter_solver_units(
    physics: BasePhysics[Any], convection: ConvectionReference | None = None
) -> Units:
    """
    Put *physics*'s context in lattice units, as a rollout's entry does.

    Seals the unit table, moves the context, and resolves the convection reference and
    the reference offsets, in the order the solver does; for a test that reads a
    physically authored physics' lattice-frame values outside a rollout. Pass the
    *convection* already resolved on the physics to see it cross the frame boundary; it
    is re- refreshed on the physics' grid afterwards.
    """
    table = physics.context.units
    if not table.sealed:
        table.seal()
    physics.context.to_solver_units()
    convection = convection or ConvectionReference.resolve(physics)
    convection.enter_lattice_frame(table, physics.logger)
    convection.refresh(physics.context.grid, physics.numeric)
    check_reference_offsets(physics)
    return table


def stream(
    velocity_set: Lattice, populations: torch.Tensor, *, degree: int = 1
) -> torch.Tensor:
    """
    *populations* (``(1, Q, *grid)``) after one streaming step on *velocity_set*.

    The standard fixed-shift stream the LBM solver builds, with a periodic grid
    and no boundary, applied to a collided population ``F``. *degree* is the degree of
    the interpolation kernel of the lattice shift.
    """
    grid = tuple(populations.shape[2:])
    operator = StandardStream(
        LBMSolverConfig(interpolation=InterpolationKernelConfig(degree=degree)),
        velocity_set,
        dist_labels=["F"],
        numeric=Numeric(dtype=populations.dtype, device=torch.device("cpu")),
    )
    operator.initialize_streaming(list(grid))
    fields = Fields.build(catalog=None, dists={"F_collided": populations})
    return operator(fields).dists["F"]


def standard_stream(
    shifts: Sequence[float],
    *,
    periodic: Sequence[int] | None = None,
    dist_labels: Sequence[str] = ("F", "G"),
    name: str = "D2Q9",
    degree: int = 1,
    family: Literal["lagrange", "bspline"] = "lagrange",
) -> StandardStream:
    """
    A standard fixed-shift stream on a *name* lattice shifted by *shifts*, not yet laid
    out on a grid (call `initialize_streaming`).

    *periodic* lists the periodic axes; ``None`` leaves the stream's own default (every
    axis periodic) and ``[]`` makes every axis open, as a case with domain faces does.
    *degree* and *family* select the interpolation kernel of the shift.
    """
    d = lattice(name, shifts=shifts)
    operator = StandardStream(
        config=LBMSolverConfig(
            interpolation=InterpolationKernelConfig(family=family, degree=degree)
        ),
        lattice=d,
        dist_labels=list(dist_labels),
        numeric=Numeric(dtype=torch.float64, device=torch.device("cpu")),
    )
    if periodic is not None:
        operator.periodic_axes = frozenset(periodic)
    return operator


def convection_reference(
    physics: BasePhysics[Any], grid: Sequence[int] | None = None
) -> ConvectionReference:
    """
    The convection reference of *physics* resolved on *grid* (the physics' own by
    default).

    The reference speed and time the rollout's time channels divide by, as the solver
    resolves them: from the physics' parameters, in whatever frame its context is in.
    """
    cells = physics.context.grid
    if grid is not None:
        cells = SpatialGrid.from_config(grid_config(grid))
    convection = ConvectionReference.resolve(physics)
    convection.refresh(cells, physics.numeric)
    return convection
