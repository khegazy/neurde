# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The resolution of a case's `units:` key into a system name and its fundamental symbols.

`resolve_units` and `parse_unit_system` turn the config into a `UnitSystem`, or into a
name alone. `build_context` calls them. The grid optimizer calls them before any context
exists (`neurde.runtime.optimize_grid`, `neurde.runtime.hydra.optimal_grid`). So they are
separate from `neurde.context.build`.

The code is lifted from the shell's units mixin, which `NeurdeContext` replaces. Here it
is a pure function of the config. The mixin resolved the name and then wrote the result
onto the model in the same pass. So nothing could ask what a case's units were without
building a solver.
"""

from __future__ import annotations

from collections.abc import Mapping

from neurde.config.common.units import UNIT_SYSTEMS, UnitsConfig, density_fluid_name
from neurde.units.system import UnitSystem


def parse_unit_system(units: str | Mapping[str, object] | None) -> str | None:
    """
    Return the system name, without building any table.

    The function takes the plain ``units`` node of a composed case. The
    ``optimize_grid`` fingerprint reads that node before any typed config exists.

    A per-variable label table does not void the name. A round-tripped table is
    authoritative metadata and not an override. `"none"` and `None` both mean no system.
    `"inherit"` is a reload-only sentinel and must already be resolved.

    Args:
        units: The ``units`` node: a system name, a mapping with a ``system`` key, or
        None.

    Returns:
        The system name, or None for no system.

    Raises:
        ValueError: If the system is ``"inherit"``, which must be resolved against the
            dataset before a context is built.
    """
    if isinstance(units, str):
        system = units
    elif isinstance(units, Mapping):
        system = units.get("system")
    else:
        system = None
    if system == "inherit":
        raise ValueError(
            "units: inherit must be resolved against the dataset before a context "
            "is built."
        )
    if system in (None, "none"):
        return None
    return str(system)


def resolve_units(units: str | UnitsConfig | None) -> UnitSystem:
    """
    Resolve the system, symbols and policy that a case's `units:` key asks for.

    A key of ``"inherit"`` raises the `ValueError` of `parse_unit_system`.

    Args:
        units: The ``units:`` key: a system name, a config, or None for no system.

    Returns:
        The unit system. For no system it has no name and no symbols, and a config still
        sets its policy.

    Raises:
        ValueError: If the system is not a named system and not ``custom``.
    """
    config = UnitsConfig(system=units) if isinstance(units, str) else units
    system = parse_unit_system(None if config is None else config.system)
    if config is None:
        return UnitSystem(None, {}, None)
    policy = {
        "density_fluid": density_fluid_name(config),
        "density_gauge": config.density_gauge,
        "temperature_gauge": config.temperature_gauge,
        "validation": config.validation or "warn",
        "tolerances": config.tolerances,
    }
    if system is None:
        return UnitSystem(None, {}, None, **policy)

    if system == "custom":
        # `UnitsConfig` refuses a custom system without both tables.
        assert config.fundamental_units is not None
        assert config.conversion_to_SI is not None
        return UnitSystem(
            system,
            config.fundamental_units.model_dump(),
            dict(config.conversion_to_SI),
            **policy,
        )

    if system not in UNIT_SYSTEMS:
        raise ValueError(
            f"unknown unit system {system!r}; "
            f"available: {sorted(UNIT_SYSTEMS)}, or custom"
        )
    return UnitSystem(system, dict(UNIT_SYSTEMS[system]), None, **policy)
