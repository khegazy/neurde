# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define UnitsConfig, the ``units:`` block that names the unit system of a case.

The block holds the unit-system name, the fundamental labels, the characteristic scales,
the tolerances and the SI conversion factors. The file also holds the symbol tables of
the named systems.

``neurde.context``, ``neurde.grid`` and ``neurde.normalization`` read the schema. The logic
that resolves it lives in ``neurde.context.units_resolution``, so this file stays a
schema.
"""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from neurde.units.fluids import FLUID_DENSITY_SI, resolve_density_reference
from neurde.units.si import si_factors
from neurde.units.tolerances import ToleranceConfig

# Fundamental-unit factors a custom ``conversion_to_SI`` table must provide.
_CONVERSION_TO_SI_KEYS = ("length", "time", "mass", "temperature")

# The unit systems that a config may name. ``lattice`` means the authored numbers are
# the lattice numbers of the solver. Construction enforces it: every characteristic
# scale must be exactly 1 (see ``neurde.simulation.scales.check_lattice_unit_system``).
# ``none`` declares a solver with no unit machinery at all (finite-volume solver). ``custom`` requires a
# full ``conversion_to_SI`` table.
UNIT_SYSTEM_NAMES = ("lattice", "SI", "CGS", "custom", "none")

# The sentinel that a reload resolves against the unit system of a stored dataset. It is
# never the system of a run. The validator accepts it and the solver does not.
RELOAD_ONLY_UNIT_SENTINEL = "inherit"

# The on-disk spelling of "this model carried no unit system". Configs author it (the
# ``units: none`` of the finite-volume solver) and the recorders write it to files. A file says the same
# word as the config, and there is no second spelling.
NO_UNIT_SYSTEM_NAME = "none"

# ``cell`` and ``step`` are the lattice spacings themselves (dx = dt = 1 by
# construction), so a lattice length is still a length. That is why these are real
# labels and not the "-" sentinel, which means "no dimension in any frame".
LATTICE_SYMBOLS = {
    "length": "cell",
    "time": "step",
    "temperature": "T0",
    "mass": "m0",
    "pressure": "p0",
    "energy": "E0",
}
SI_SYMBOLS = {
    "length": "m",
    "time": "s",
    "temperature": "K",
    "mass": "kg",
    "pressure": "Pa",
    "energy": "J",
}
CGS_SYMBOLS = {
    "length": "cm",
    "time": "s",
    "temperature": "K",
    "mass": "g",
    "pressure": "Ba",
    "energy": "erg",
}

UNIT_SYSTEMS = {"lattice": LATTICE_SYMBOLS, "SI": SI_SYMBOLS, "CGS": CGS_SYMBOLS}
"""
The fundamental symbols of each named system.

A custom system states its own.
"""


def validate_unit_system_name(name: str) -> str:
    """
    Return a unit-system name after checking it against the allow-list.

    The check runs on :attr:`UnitsConfig.system`, so a bad name fails when the config is
    built and not inside the units resolver.

    Args:
        name: The unit-system name from the config.

    Returns:
        The name, unchanged.

    Raises:
        ValueError: If ``name`` is neither in ``UNIT_SYSTEM_NAMES`` nor the reload
            sentinel ``inherit``.
    """
    if name not in UNIT_SYSTEM_NAMES + (RELOAD_ONLY_UNIT_SENTINEL,):
        raise ValueError(
            f"Unknown unit system {name!r}. Available: {list(UNIT_SYSTEM_NAMES)} "
            f"(or {RELOAD_ONLY_UNIT_SENTINEL!r} when reloading a dataset)."
        )
    return name


class FundamentalUnitsConfig(BaseModel):
    """
    The six unit labels of a ``system: custom`` unit system.

    The labels are metadata only, for example ``length="ft"`` or ``time="min"``. The
    lattice gauge comes from ``characteristic_scales`` and from the ``resolution`` of
    the spatial and temporal discretization. Both are authored in these custom units.

    The factors that convert the custom units to SI come from
    ``UnitsConfig.conversion_to_SI``. They resolve physical constants such as the
    specific gas constant. Building a custom system requires all the labels.
    """

    model_config = ConfigDict(extra="forbid")

    # The label of the length unit, for example ``ft``. The six labels name the custom
    # units and convert nothing.
    length: str
    # The label of the time unit, for example ``min``.
    time: str
    # The label of the mass unit.
    mass: str
    # The label of the temperature unit.
    temperature: str
    # The label of the pressure unit.
    pressure: str
    # The label of the energy unit.
    energy: str


PositiveScale = Annotated[float, Field(gt=0, allow_inf_nan=False)]
"""A characteristic scale: a finite number above zero.

A scale divides a case's number into the solver's, so zero, a negative number, an
infinity and a NaN all turn the conversion into nonsense.
"""


class CharacteristicScalesConfig(BaseModel):
    """
    The reference scales that set the lattice gauge.

    The length and time scales are pinned to the ``resolution`` of the spatial and
    temporal discretization. Density and temperature are free gauge choices with no
    physical constraint. They are chosen so that lattice averages are O(1). Both default
    to 1, the identity, which leaves the simulation unchanged unless set.

    ``density`` is the single physical density reference rho0_p. It is a number, used
    directly, or a named-fluid string such as ``water``.
    :func:`neurde.units.fluids.resolve_density_reference` resolves a name in the unit
    system of the run.

    Every scale is finite and above zero. Under ``lattice`` and ``none`` no conversion
    reads a scale, so the context build refuses a stated one other than 1.
    """

    model_config = ConfigDict(extra="forbid")

    # The physical density reference ``rho0_p``. A number stands as it is. A fluid name
    # resolves in the unit system of the run.
    density: PositiveScale | str = 1.0
    # The free temperature scale of the lattice gauge. 1 leaves the run unchanged.
    temperature: PositiveScale = 1.0
    # What one solver length unit measures, in the units of the case. Only a run with an
    # adaptive step (a finite-volume run) states it. A fixed step pins it to the cell
    # size. The default of an adaptive run is the cell size too.
    length: PositiveScale | None = None
    # What one solver time unit measures, in the units of the case. A run with an
    # adaptive step has no step to take it from, so a physical one states it. A fixed
    # step pins it to the step and refuses a stated value here.
    time: PositiveScale | None = None

    @field_validator("density")
    @classmethod
    def _known_fluid(cls, density: float | str) -> float | str:
        if isinstance(density, str) and density.strip().lower() not in FLUID_DENSITY_SI:
            raise ValueError(
                f"unknown fluid {density!r} for the density scale; known fluids: "
                f"{sorted(FLUID_DENSITY_SI)}. Give a number instead, or add the fluid "
                "(with its reference conditions and a source) to FLUID_DENSITY_SI."
            )
        return density


def density_fluid_name(units: UnitsConfig | None) -> str | None:
    """
    Return the named-fluid density reference of a units block.

    Args:
        units: The units block of a case, or ``None``.

    Returns:
        The fluid name when ``characteristic_scales.density`` is a string. ``None`` when
        ``units`` is ``None``, has no scales, or gives a number.
    """
    if units is None or units.characteristic_scales is None:
        return None
    density = units.characteristic_scales.density
    return density if isinstance(density, str) else None


class UnitsConfig(BaseModel):
    """The ``units:`` block of a case: the unit system and its gauge scales."""

    model_config = ConfigDict(extra="forbid")

    # The unit system: ``lattice``, ``SI``, ``CGS``, ``custom`` or ``none``. ``none`` is
    # for the finite-volume solver. ``inherit`` serves a dataset reload only.
    system: Annotated[str, BeforeValidator(validate_unit_system_name)]
    # The labels of a ``custom`` system.
    fundamental_units: FundamentalUnitsConfig | None = None
    # The gauge scales. Absent means density and temperature scales of 1.
    characteristic_scales: CharacteristicScalesConfig | None = None
    # The mode of the startup normalization validation. ``strict`` prints the full
    # report and raises on any FAIL. ``warn`` records and logs only. ``off`` disables
    # it. Unset means ``warn``. The ``optimize_grid`` app already validated a grid that
    # it derived, strictly.
    validation: Literal["strict", "warn", "off"] | None = None
    # The errors that the startup checks and the grid derivation hold the run to.
    tolerances: ToleranceConfig = ToleranceConfig()
    # The label that a reloaded dataset gives each quantity. ``None`` means the dataset
    # stored no table.
    unit_labels: dict[str, str] | None = None
    # For ``system: custom`` only: the multiplicative factor from each fundamental
    # custom unit to SI. For example
    # ``{length: 0.3048, time: 60, mass: 0.4536, temperature: 0.5556}`` for feet,
    # minutes, pounds and Rankine. Each factor has the unit SI per custom unit, the SI
    # value of one custom unit, such as length in m/ft. Multiply to go from custom to SI
    # and divide to go from SI to custom. The factors resolve physical constants, such
    # as the specific gas constant, through an SI round trip. A custom system requires
    # them. A named system ignores them.
    conversion_to_SI: dict[str, Any] | None = None  # noqa: N815  (SI is an acronym)

    @property
    def symbols(self) -> dict[str, str]:
        """The six fundamental symbols: a named table, or the custom labels."""
        if self.system == "custom":
            assert self.fundamental_units is not None
            return self.fundamental_units.model_dump()
        return dict(UNIT_SYSTEMS.get(self.system, {}))

    @property
    def density_gauge(self) -> float:
        """
        The density scale: a number, or the density of a named fluid.

        The case gives the number, or the density of the fluid in the unit system of the
        run. ``water`` is 997 in SI, 0.997 in CGS and 1 in a lattice run.
        """
        if self.characteristic_scales is None:
            return 1.0
        return resolve_density_reference(
            density=self.characteristic_scales.density,
            si=si_factors(
                None if self.system == NO_UNIT_SYSTEM_NAME else self.system,
                self.conversion_to_SI,
            ),
        )

    @property
    def temperature_gauge(self) -> float:
        """The free temperature scale, 1 unless the case states one."""
        if self.characteristic_scales is None:
            return 1.0
        return self.characteristic_scales.temperature

    @model_validator(mode="after")
    def _custom_units(self) -> UnitsConfig:
        if self.system != "custom":
            return self
        if self.fundamental_units is None:
            raise ValueError(
                "If custom unit system is requested then the fundamental units "
                "must be provided"
            )
        # A custom system needs conversion_to_SI factors so that physical constants,
        # such as the specific gas constant, resolve through an SI round trip. Each
        # factor is the SI value of one custom unit (value_SI = value_custom * factor),
        # so all must be finite and strictly positive. A multiplicative temperature
        # factor also implies an absolute scale (Kelvin or Rankine).
        if not isinstance(self.conversion_to_SI, dict):
            raise ValueError(
                "A custom unit system requires a 'conversion_to_SI' dict with "
                f"factors {list(_CONVERSION_TO_SI_KEYS)}, each in units of "
                "SI/custom (the SI value of one custom unit, e.g. length=0.3048 "
                "for feet: 0.3048 m/ft)."
            )
        missing = [k for k in _CONVERSION_TO_SI_KEYS if k not in self.conversion_to_SI]
        if missing:
            raise ValueError(
                f"'conversion_to_SI' is missing the required "
                f"{'factor' if len(missing) == 1 else 'factors'} {missing}. "
                f"Required: {list(_CONVERSION_TO_SI_KEYS)}."
            )
        bad = {
            k: self.conversion_to_SI[k]
            for k in _CONVERSION_TO_SI_KEYS
            if not (
                isinstance(self.conversion_to_SI[k], (int, float))
                and not isinstance(self.conversion_to_SI[k], bool)
                and math.isfinite(self.conversion_to_SI[k])
                and self.conversion_to_SI[k] > 0
            )
        }
        if bad:
            raise ValueError(
                "'conversion_to_SI' factors must be finite and strictly positive; "
                f"got {bad}. (A multiplicative temperature factor also implies an "
                "absolute scale — Kelvin/Rankine, not Fahrenheit/Celsius.)"
            )
        return self
