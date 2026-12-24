# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Build a `NeurdeContext` in one pass.

`build_context` builds the context of a composed run. `lattice_context` builds one with
no case behind it. The file is separate from `neurde.context.context` because
`NeurdeContext` is a record and this file holds the order that fills it. The rules for
the physics dimension are in `neurde.context.dimension`. Only this file of the package
imports the physics registry and the obstacle loader, so it sits above the physics.

`build_context` is one function with one order. The context it returns holds only
resolved values. Only its grid and parameters ever move, with the normalization bracket.
No velocity set is built here. The physics dimension comes from the authored
``physics.parameters.dimension`` or the mesh, never from ``lattice.D``. The lattice
class supplies pinned thermodynamic constants at lift time. The kinetic solver builds
the set it steps on.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from neurde.config.common.discretization import (
    DiscretizationConfig,
)
from neurde.config.common.lattice import LatticeConfig
from neurde.config.common.units import UnitsConfig, density_fluid_name
from neurde.config.components.physics import PhysicsConfig
from neurde.config.plain import to_plain_value
from neurde.config.run_models import SolverRunConfig
from neurde.context.assets import fetch
from neurde.context.context import NeurdeContext
from neurde.context.dimension import (
    physics_dimension,
    require_dimension_within_reach,
    resolve_dimension,
)
from neurde.context.identity import Identity
from neurde.context.numeric import Numeric
from neurde.context.porous_medium import build_porous_medium
from neurde.context.reload import Reload
from neurde.context.units_resolution import resolve_units
from neurde.grid import SpatialGrid, TimeAxis
from neurde.grid.porous_medium import PorousMedium
from neurde.logging import NeurdeProcessLog
from neurde.runtime.distributed.layout import DomainDecomposition
from neurde.utils.device import get_device

if TYPE_CHECKING:
    from neurde.obstacles.case_obstacles import CaseObstacles
from neurde.fields.variables.registry import Variables
from neurde.lattice import get_velocity_set
from neurde.physics_schemes.registry import get_physics_family, solver_family_of
from neurde.units.conversion import ConversionFactors
from neurde.units.table import Units

# What a lattice run's characteristic scales are when the case states none: the
# identity, because a lattice quantity is already in lattice units.
LATTICE_SCALES: Mapping[str, float] = {
    "mass": 1.0,
    "length": 1.0,
    "time": 1.0,
    "temperature": 1.0,
}


def build_context(
    run_cfg: SolverRunConfig,
    *,
    discretization: DiscretizationConfig,
    device: torch.device | str,
    domain_decomposition: DomainDecomposition | None = None,
    reload: Reload | None = None,
    logger: NeurdeProcessLog,
) -> tuple[NeurdeContext, CaseObstacles]:
    """
    Build a run's context, stages 1 to 4, in one pass, and the case's obstacles.

    `build_solver` and `get_model` call it once per model, through
    ``neurde._build_run_context``. A model is built for one grid, and its context is
    never rebuilt. The physics is the case's and the precision is the launch's. A reload
    wins over the case: it is what a reloaded dataset recorded, namely its unit system,
    its label table and its characteristic scales.

    The obstacles are built once, after the cheap checks, on the model's grid. The
    parameters hook reads them and can set a plate's velocity. The caller hands the same
    objects to the host, whose solver steps them.

    Args:
        run_cfg: The composed run. Its case gives the physics, the lattice, the units, the
            obstacles and the assets. Its precision gives the dtype.
        discretization: The resolved grid and time axis that the model steps on, in the
            case's units.
        device: The device of every tensor of the context.
        domain_decomposition: The decomposition of the grid over ranks. None means one
            rank owns the whole grid.
        reload: What a reloaded dataset recorded. None for a run with no dataset.
        logger: The process log that the parameters hook writes to.

    Returns:
        The context, and the case's obstacles on the context's grid. The context does
        not keep the obstacles.

    Raises:
        ValueError: If the case resolves a gas constant other than 1 under the
            ``lattice`` or ``none`` unit system. Also if a fixed-step case states
            characteristic length or time scales, or an adaptive case in a physical unit
            system states no time scale. Also the errors of
            `neurde.context.dimension.physics_dimension`.
    """
    from neurde.obstacles.loader import load_case_obstacles
    from neurde.physics_schemes.base.parameters import (
        complete_parameters,
        declare_physics_units,
        parameters_hook,
    )

    case = run_cfg.simulation

    # Stage 1a: numeric policy, and the velocity-set class, whose dimension and
    # reference temperature the stages below read without a set being built.
    numeric = Numeric(dtype=run_cfg.precision.torch_dtype, device=get_device(device))
    velocity_set = get_velocity_set(case.lattice)

    # Stage 1b: the grid, and this rank's view of it.
    grid = SpatialGrid.from_config(discretization)
    time = TimeAxis.from_config(discretization)
    layout = (domain_decomposition or DomainDecomposition.disabled()).for_grid(
        grid.counts
    )

    # Stage 1c: the physics dimension, checked against the lattice and the grid, and
    # stated once on the grid.
    dimension = physics_dimension(case, grid)
    grid = replace(grid, physical_dimension=dimension)

    # Stage 1d: the physics class and the unit system.
    physics_cls = get_physics_family(
        case.physics.type, solver_family_of(case.solver.type)
    )
    # A reload's system, labels and scales are the file's. How strictly to validate
    # and which fluid the density refers to are the case's, always.
    case_units = (
        UnitsConfig(system=case.units) if isinstance(case.units, str) else case.units
    )
    units_config = reload.units if reload is not None else case_units

    # Stage 1e: the case's obstacles at step zero, which the parameters can take a
    # length from. They are not kept on the context: their geometry moves over a
    # rollout, so they are the solver's.
    obstacles = load_case_obstacles(run_cfg, grid, numeric)

    initial_conditions = to_plain_value(case.initial_conditions) or {}
    units = resolve_units(units_config)

    completed_parameters = complete_parameters(
        physics_cls,
        case.physics.parameters,
        grid=grid,
        obstacles=obstacles,
        initial_conditions=initial_conditions,
        case_hook=parameters_hook(run_cfg),
        case_id=case.id,
        members=case.N_simulations,
        numeric=numeric,
        logger=logger,
    )
    # Stage 2: the four scales, asked with the physics dimension.
    # A reload's stored scales win, all four: the file's numbers were written against
    # them.
    D = dimension
    if reload is not None and reload.characteristic_scales:
        scales = dict(reload.characteristic_scales)
    else:
        if units_config.system in ("lattice", "none"):
            # The case's numbers are the solver's: a lattice-Boltzmann grid has unit
            # spacing, and a finite-volume mesh keeps its own coordinates.
            _refuse_scales_without_conversion(units_config)
            scales = dict(LATTICE_SCALES)
        else:
            length, time_scale = _length_and_time_scales(grid, time, units_config)
            scales = {
                "mass": units_config.density_gauge * length**D,
                "length": length,
                "time": time_scale,
                "temperature": units_config.temperature_gauge,
            }
        # A physics whose equation of state pins the lattice temperature overrides
        # the free gauge, so the lattice gas constant comes out at 1.
        pinned = physics_cls.PhysicsParameters.eos_temperature_scale(
            completed_parameters,
            length=scales["length"],
            time=scales["time"],
            units=units,
        )
        if pinned is not None:
            if units_config.system in ("lattice", "none") and not math.isclose(
                pinned, 1.0
            ):
                raise ValueError(
                    f"the case resolves a gas constant of {1.0 / pinned:g} under units: "
                    f"{units_config.system}, where it is 1 by convention (the case's "
                    "numbers are the solver's, so nothing converts the temperature that a "
                    "gas constant of another value needs). Drop R_specific / molar_mass, "
                    "or write the case in a physical unit system (SI, CGS, custom), whose "
                    "temperature scale absorbs it."
                )
            scales["temperature"] = pinned
    # Stage 2b: the parameters, in the case's units: a physics whose temperature is the
    # lattice variance states it in the temperature unit of the scales above.
    physics_parameters = physics_cls.PhysicsParameters.from_case_parameters(
        completed_parameters,
        numeric=numeric,
        reference_temperature=velocity_set.reference_temperature,
        temperature_scale=scales["temperature"],
        units=units,
    )
    # The unit system is fixed here. The table starts with the core quantities, and
    # below the physics': the context holds the physics' parameters, so its table
    # holds their units from the start. Every other model adds its own as it is
    # built, and the host seals the table once they all have. A reload's label table
    # is the record of what the file's numbers mean, so it wins over any label a model
    # declares.
    # How strictly to validate and which fluid the density refers to are the case's,
    # always. The system, symbols and gauges are the reload's when there is one.
    units = replace(
        units,
        density_fluid=density_fluid_name(case_units),
        validation=case_units.validation or "warn",
    )
    conversion = ConversionFactors.from_characteristic_scales(scales, D)
    run_units = Units(units, conversion, stored_labels=units_config.unit_labels or {})

    # Stage 3: the identity, from config alone.
    identity = Identity.from_run(run_cfg)

    # Stage 4: the context.
    context = NeurdeContext(
        units=run_units,
        variables=Variables(),
        grid=grid,
        time=time,
        layout=layout,
        numeric=numeric,
        physics_cls=physics_cls,
        physics_parameters=physics_parameters,
        identity=identity,
        initial_conditions=initial_conditions,
        assets={name: fetch(spec) for name, spec in case.assets.items()},
    )
    declare_physics_units(
        physics_cls,
        context.units,
        context.variables,
        components=context.grid.components,
        physics_parameters=context.physics_parameters,
        initial_conditions=initial_conditions,
    )
    porous_medium = None
    if case.porous_medium is not None:
        porous_medium = build_porous_medium(
            case.porous_medium, layout=layout, numeric=numeric
        )
        context.declare(PorousMedium.variables(context.grid.D), {"porosity": None})
    grid = replace(
        grid,
        link_frame=physics_cls.link_frame(context),
        porous_medium=porous_medium,
    )
    return replace(context, grid=grid), obstacles


def _refuse_scales_without_conversion(units_config: UnitsConfig) -> None:
    """
    Refuse a stated characteristic scale under a system that converts by none.

    Under ``lattice`` and ``none`` the case's numbers are the solver's, so every scale
    is 1 and a stated one is ignored. A stated value of exactly 1 is the identity and
    stands. Any other is refused, so that it does not go unread.

    Args:
        units_config: The units block of a ``lattice`` or ``none`` case.

    Raises:
        ValueError: If ``characteristic_scales`` states a length, time, density or
            temperature scale other than 1.
    """
    stated = units_config.characteristic_scales
    if stated is None:
        return
    ignored = {
        "length": stated.length,
        "time": stated.time,
        "density": units_config.density_gauge,
        "temperature": units_config.temperature_gauge,
    }
    refused = [
        f"{name} = {value!r}"
        for name, value in ignored.items()
        if value is not None and value != 1.0
    ]
    if refused:
        raise ValueError(
            f"units: {units_config.system} converts by no scale (the case's numbers are "
            "the solver's), so units.characteristic_scales would be ignored: "
            f"{', '.join(refused)}. Drop them, or write the case in a physical unit "
            "system (units: SI, CGS or custom), which converts by them."
        )


def _length_and_time_scales(
    grid: SpatialGrid, axis: TimeAxis, units_config: UnitsConfig
) -> tuple[float, float]:
    """
    Return what one solver length unit and one solver time unit measure.

    A fixed-step run measures them as its cell and its step. The discretization pins
    them, and a case that states them as well is refused. An adaptive run chooses its
    step from the CFL condition as it goes, so there is no step to convert times by. The
    case states the time scale (`units.characteristic_scales.time`). The length scale
    defaults to the cell size, as for a fixed step.

    Returns:
        The pair ``(length, time)``: what one solver length unit and one solver time
        unit measure, in the case's physical units.

    Raises:
        ValueError: If a fixed-step case states a length or a time scale. Also if an
            adaptive case states no time scale.
    """
    stated = units_config.characteristic_scales
    length = None if stated is None else stated.length
    time = None if stated is None else stated.time
    if axis.dt is not None:
        if length is not None or time is not None:
            raise ValueError(
                "units.characteristic_scales.length and .time are for a run whose step "
                "is adaptive; a fixed step pins them to the cell size and the step "
                f"(discretization.spatial.resolution={grid.dx}, "
                f"temporal.resolution={axis.dt})."
            )
        return grid.dx, axis.dt
    if time is None:
        raise ValueError(
            f"the temporal axis is {axis.type!r}, so there is no fixed step to "
            f"convert times by, and units={units_config.system!r} needs a time scale: "
            "state units.characteristic_scales.time (what one solver time unit "
            "measures, in the case's units)."
        )
    return (grid.dx if length is None else length), time


def lattice_context(
    physics_config: PhysicsConfig,
    *,
    lattice_config: LatticeConfig,
    discretization: DiscretizationConfig,
    domain_decomposition: DomainDecomposition | None = None,
    numeric: Numeric,
    logger: NeurdeProcessLog,
    characteristic_scales: Mapping[str, float] | None = None,
) -> NeurdeContext:
    """
    Build a context from a discretization and a physics, with no case behind it.

    A finite-volume fixture or a synthetic-data generator states its physics directly
    and not through a composed run. Everything the context holds is still real. The grid
    is the one given, and the parameters close as a run's do (``complete_parameters``).
    A Mach number and a Reynolds number give the viscosity. The reference length is the
    first length of the grid, because there is no obstacle and no case hook. The scales
    are the identity unless *characteristic_scales* gives others, because lattice units
    are what such a model works in. The context has no `identity`, because nothing the
    model does is recorded as a run's data.

    Args:
        physics_config: The physics block, with its type and its parameters.
        lattice_config: The lattice, which gives the reference temperature.
        discretization: The resolved grid and time axis that the model steps on.
        domain_decomposition: The decomposition of the grid over ranks. None means one
            rank owns the whole grid.
        numeric: The device and precision of the context.
        logger: The process log that receives the source of the reference length.
        characteristic_scales: The four scales ``mass``, ``length``, ``time`` and
            ``temperature``. None means the identity (`LATTICE_SCALES`).

    Returns:
        The context, with no identity, no porous medium and no assets.

    Raises:
        ValueError: If the physics block has no parameters. Also if the physics
            dimension lies outside ``[1, grid.D]``, or the parameters stay open after
            the closure.
    """
    physics_cls = get_physics_family(physics_config.type, "lbm")
    authored = physics_config.parameters
    if authored is None:
        raise ValueError(f"{physics_cls.__name__} requires physics.parameters.")
    grid = SpatialGrid.from_config(discretization)
    time = TimeAxis.from_config(discretization)
    layout = (domain_decomposition or DomainDecomposition.disabled()).for_grid(
        grid.counts
    )
    dimension = resolve_dimension(authored, grid.D)
    require_dimension_within_reach(
        dimension,
        grid.D,
        out_of_plane=authored.out_of_plane,
        detail=f"physics dimension {dimension}, the grid has dimension {grid.D}",
    )
    grid = replace(grid, physical_dimension=dimension)
    from neurde.physics_schemes.base.parameters import (
        complete_parameters,
        declare_physics_units,
    )

    completed = complete_parameters(
        physics_cls,
        authored,
        grid=grid,
        initial_conditions={},
        case_hook=None,
        case_id=physics_config.type,
        members=1,
        numeric=numeric,
        logger=logger,
    )

    # No unit system to convert out of. Every scale is 1 and the conversion is the
    # identity.
    units = Units(
        resolve_units("lattice"),
        ConversionFactors.from_characteristic_scales(
            dict(characteristic_scales or LATTICE_SCALES), dimension
        ),
    )
    variables = Variables()
    declare_physics_units(physics_cls, units, variables, components=grid.components)
    velocity_set = get_velocity_set(lattice_config)
    physics_parameters = physics_cls.PhysicsParameters.from_case_parameters(
        completed,
        numeric=numeric,
        reference_temperature=velocity_set.reference_temperature,
        units=units.system,
    )
    return NeurdeContext(
        units=units,
        variables=variables,
        grid=grid,
        time=time,
        layout=layout,
        physics_cls=physics_cls,
        physics_parameters=physics_parameters,
        numeric=numeric,
    )
