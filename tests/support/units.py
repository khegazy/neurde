# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Unit tables as test oracles: the core quantities rendered per name, a physics' own
table built the way a run builds it, and the union of every factor any physics can
contribute (for oracles that compare across cases).

Keeping the union here rather than in ``neurde`` is deliberate: "every factor any
physics could contribute" is a property of the test oracles, not something a solver
should ever ask for.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import neurde.physics_schemes.plugins  # noqa: F401  (populates PHYSICS_REGISTRY)
import torch
from neurde.config.common.units import UNIT_SYSTEMS
from neurde.config.components.runtime_control import RuntimeControlConfig
from neurde.config.physics.base import BaseParameters
from neurde.config.tagged_unions import validate_physics_config
from neurde.context.build import LATTICE_SCALES
from neurde.context.numeric import Numeric
from neurde.context.units_resolution import resolve_units
from neurde.fields.variables.names import viscous_time_key
from neurde.fields.variables.populations import (
    COMPONENT_SUFFIXES,
    DIST_FAMILY_SUFFIXES,
    component_labels,
)
from neurde.fields.variables.registry import Variables
from neurde.fields.variables.spec import declared_dimensions
from neurde.kinetic.moments import summed_moments
from neurde.physics_schemes.base.parameters import declare_physics_units
from neurde.physics_schemes.base.physics import BasePhysics
from neurde.physics_schemes.registry import PHYSICS_REGISTRY, get_populations
from neurde.runtime.control.driven import driven_declarations
from neurde.units.conversion import ConversionFactors
from neurde.units.dimension import DIMENSIONLESS, UnitDimension
from neurde.units.labels import DIMENSIONLESS_LABEL
from neurde.units.quantities import CORE_QUANTITIES, quantity_factor, quantity_label
from neurde.units.system import UnitSystem
from neurde.units.table import UnitEntry, Units
from pydantic import BaseModel
from tests.support.assertions import narrow, present

SI_FUNDAMENTAL_UNITS = UNIT_SYSTEMS["SI"]
CGS_FUNDAMENTAL_UNITS = UNIT_SYSTEMS["CGS"]
LATTICE_FUNDAMENTAL_UNITS = UNIT_SYSTEMS["lattice"]

FUNDAMENTAL_UNITS = tuple(SI_FUNDAMENTAL_UNITS)
"""The base quantities a unit system names: length, time, temperature, mass, …"""


def core_labels(system: str | Mapping[str, str], dim: int = 3) -> dict[str, str]:
    """Every core quantity's label, in `system` (a name or its symbol table)."""
    symbols = UNIT_SYSTEMS[system] if isinstance(system, str) else system
    return {
        name: DIMENSIONLESS_LABEL
        if dimension is None
        else quantity_label(name, dimension, symbols, dim)
        for name, dimension in CORE_QUANTITIES.items()
    }


def core_factors(
    characteristic_scales: Mapping[str, float], dim: int = 3
) -> dict[str, float]:
    """Every dimensional core quantity's conversion factor, for these scales."""
    conversion = ConversionFactors.from_characteristic_scales(
        dict(characteristic_scales), dim
    )
    return {
        name: quantity_factor(dimension, conversion, dim)
        for name, dimension in CORE_QUANTITIES.items()
        if dimension is not None
    }


def factors_of(table: Units) -> dict[str, float]:
    """The factor of every dimensional entry of *table*, keyed by name."""
    return {
        name: entry.factor for name, entry in table.items() if entry.factor is not None
    }


IDENTITY_SCALES = {"mass": 1.0, "length": 1.0, "time": 1.0, "temperature": 1.0}


def stub_entry(
    factor: float | None, *, offset: float = 0.0, label: str = "x"
) -> UnitEntry:
    """An entry with exactly this factor and offset, for a hand-built table."""
    return UnitEntry(dimension=None, label=label, factor=factor, offset=offset)


def units_table(
    system: str = "SI",
    characteristic_scales: Mapping[str, float] = IDENTITY_SCALES,
    dim: int = 2,
    *,
    stored_labels: Mapping[str, str] | None = None,
    entries: Mapping[str, UnitEntry] | None = None,
) -> Units:
    """
    A `UnitTable` for a test that needs a hand-built one.

    Built through the real constructor, so the system, symbols and conversion are
    what a run would have; `entries` replace the whole table when a test wants exactly
    the entries it names and nothing else (no run can make such a table, which is
    the point: it isolates the conversion under test from the declarations).
    `stored_labels` are a reloaded file's own labels, which replace the rendered ones.
    """
    table = Units(
        resolve_units(system),
        ConversionFactors.from_characteristic_scales(dict(characteristic_scales), dim),
        stored_labels=dict(stored_labels or {}),
    )
    if entries is not None:
        table._entries = dict(entries)
    return table


def physics_dimensions(
    physics_cls: type[BasePhysics], dim: int
) -> dict[str, UnitDimension | None]:
    """The dimension of each name that a physics states, in its variables and beside them."""
    return {
        **declared_dimensions(physics_cls.variables(dim)),
        **physics_cls.unit_dimensions(dim),
    }


def all_physics_table(
    scales: Mapping[str, float] = IDENTITY_SCALES, dim: int = 3, system: str = "SI"
) -> Units:
    """The core table plus every registered physics' declared quantities."""
    table = units_table(system, scales, dim)
    for physics_cls in PHYSICS_REGISTRY.values():
        table.declare(unit_dimensions=physics_dimensions(physics_cls, dim))
    return table


def physics_table(
    physics_cls: type[BasePhysics[Any]],
    *,
    D: int = 2,
    scales: Mapping[str, float] | None = None,
    system: str = "lattice",
    parameters: object | None = None,
) -> Units:
    """
    The unit table for `physics_cls`; identity scales unless the caller states others.

    A physics whose equation of state pins the lattice temperature gets that pin
    applied here, because `build_context` applies it before a run's physics is
    constructed and a physics-only test has no builder to do it. Pass
    `parameters` when the pin depends on them, as the compressible gas
    constant does.
    """
    resolved = dict(scales or LATTICE_SCALES)
    if parameters is not None or physics_cls.PhysicsParameters.lattice_variance:
        if parameters is None:
            param_model = None
        elif isinstance(parameters, Mapping):
            typed = validate_physics_config(
                _physics_config_for(physics_cls, parameters=dict(parameters))
            )
            param_model = typed.parameters
        else:
            param_model = parameters
        pinned = physics_cls.PhysicsParameters.eos_temperature_scale(
            param_model,
            length=resolved["length"],
            time=resolved["time"],
            units=resolve_units(system),
        )
        if pinned is not None:
            resolved["temperature"] = pinned
    table = Units(
        resolve_units(system), ConversionFactors.from_characteristic_scales(resolved, D)
    )
    declare_physics_units(physics_cls, table, Variables(), components=D)
    return table


def lift_physics_parameters(
    physics_cls: type[BasePhysics[Any]],
    parameters: BaseModel | Mapping[str, Any],
    *,
    lattice: Any,
    units: UnitSystem,
    temperature_scale: float = 1.0,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    dimension: int,
) -> Any:
    """
    Lift compose-style ``parameters`` the way ``build_context`` does before bind.

    ``dimension`` is the physics dimension (from mesh or case), never ``lattice.D``.
    """
    if isinstance(parameters, Mapping):
        typed = validate_physics_config(
            _physics_config_for(physics_cls, parameters=dict(parameters))
        )
        authored = typed.parameters
    else:
        authored = parameters
    if authored is None:
        raise ValueError(f"{physics_cls.__name__} requires physics.parameters.")
    authored = narrow(authored, BaseParameters)
    if authored.dimension is None:
        authored = authored.model_copy(update={"dimension": dimension})
    numeric = Numeric(dtype=dtype, device=torch.device(device))
    return physics_cls.PhysicsParameters.from_case_parameters(
        authored,
        numeric=numeric,
        reference_temperature=lattice.reference_temperature,
        temperature_scale=temperature_scale,
        units=units,
    )


def driven_factors(control: RuntimeControlConfig | None, dim: int) -> dict[str, float]:
    """
    The factor of each value runtime control drives, by its recorded name.

    The run declares these from its own bindings (``<control_id>_gain`` for a source),
    so no physics' table has them. Only dimensionless ones are covered, whose factor is
    1 in every system; the first dimensional drive an invariance case carries needs its
    row here.
    """
    if control is None:
        return {}
    _, dimensions = driven_declarations(control.bindings, D=dim)
    dimensional = sorted(n for n, d in dimensions.items() if d != DIMENSIONLESS)
    if dimensional:
        raise NotImplementedError(f"no oracle factor for driven values {dimensional}")
    return dict.fromkeys(dimensions, 1.0)


def all_scale_factors(characteristic_scales: dict, dim: int) -> dict[str, float]:
    """Central factor table plus every registered physics' own factors."""
    factors = core_factors(characteristic_scales, dim=dim)
    conversion = ConversionFactors.from_characteristic_scales(
        characteristic_scales, dim
    )
    for physics_cls in PHYSICS_REGISTRY.values():
        factors.update(
            {
                name: quantity_factor(dimension, conversion, dim)
                for name, dimension in physics_dimensions(physics_cls, dim).items()
                if dimension is not None
            }
        )
    return factors


def all_unit_labels(fundamental_units: dict, dim: int = 3) -> dict[str, str]:
    """Every physics' declared unit labels at spatial dimension ``dim``."""
    labels: dict[str, str] = {}
    for physics_cls in PHYSICS_REGISTRY.values():
        labels.update(
            {
                name: DIMENSIONLESS_LABEL
                if dimension is None
                else quantity_label(name, dimension, fundamental_units, dim)
                for name, dimension in physics_dimensions(physics_cls, dim).items()
            }
        )
    return labels


def population_factors(
    physics_cls, base: dict[str, float], dim: int
) -> dict[str, float]:
    """
    One physics' populations and their derived family, keyed by name.

    A population's factor is the factor of the quantity its moment reconstructs
    (``neurde.fields.variables.table.population_units``). Unlike the helpers above
    this takes ONE physics rather than the union: the same label means different
    things in different physics -- ``F`` reconstructs a density in four of them
    and a height in shallow water -- so a union would be ambiguous exactly where
    it matters.

    ``base`` is the merged factor table the moment names resolve in, ``dim`` the spatial
    dimension (a vector population has one component per axis).

    Each population also has the relaxation time the step recorded for it
    (``viscous_time_<label>``), a time.

    A vector population also has the per-component copies the restack holds as
    scalar populations of their own (``Gmag_alpha0``, and its equilibrium and
    post-collision twins). They reconstruct the same moment as the parent, so they take the same
    factor -- and the solver declares them, so the table must have them.
    """
    factors: dict[str, float] = {}
    lbm = get_populations(present(physics_cls.registered_name), "lbm")
    components = lbm.vector_components(dim)
    for dist, moment in summed_moments(lbm.moments).items():
        # the viscous time the step applied to the population is a time
        factors[viscous_time_key(dist)] = base["time"]
        names = [f"{dist}{suffix}" for suffix in DIST_FAMILY_SUFFIXES]
        for component in component_labels(dist, components.get(dist, 0)):
            names += [f"{component}{suffix}" for suffix in COMPONENT_SUFFIXES]
        for name in names:
            factors[name] = base[moment]
    return factors


def physics_declared_names() -> frozenset[str]:
    """
    The names no physics-less model carries.

    Useful for asserting the negative: a bare mixin must NOT know
    ``gravity``, so that an undeclared name fails loudly instead of quietly
    inheriting a central entry.
    """
    names: set[str] = set()
    for physics_cls in PHYSICS_REGISTRY.values():
        names.update(
            name
            for name, dimension in physics_dimensions(physics_cls, 3).items()
            if dimension is not None
        )
    return frozenset(names)


def _physics_config_for(cls: type, **sections: Any) -> dict[str, Any]:
    from tests.support.cases import physics_config_for

    return physics_config_for(cls, **sections)


def physical_units(
    system: str | None,
    conversion_to_SI: dict[str, float] | None = None,  # noqa: N803
) -> UnitSystem:
    """A unit system by name, with a custom system's SI factors; no symbols or
    gauges."""
    return UnitSystem(system, {}, conversion_to_SI)


def identity_conversion(dim: int) -> ConversionFactors:
    """The factors of a lattice run: every base scale is 1."""
    return ConversionFactors.from_characteristic_scales(
        {"mass": 1.0, "length": 1.0, "time": 1.0, "temperature": 1.0}, dim
    )
