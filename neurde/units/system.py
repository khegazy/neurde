# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The unit system that the ``units:`` block of a case resolves to.

``UnitSystem`` is a frozen record. It holds the system name, the base symbols, the SI
factors of a custom system, the gauges, the validation mode and the tolerances. It is
separate from ``conversion.py`` because many modules in the physics, context and
optimizer layers read this record without the conversion factors.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from neurde.units.si import si_factors
from neurde.units.tolerances import ToleranceConfig

ValidationMode = Literal["strict", "warn", "off"]


@dataclass(frozen=True, slots=True)
class UnitSystem:
    """
    The unit system that a case's ``units:`` block resolves to, with its policy.

    The record is fixed when the context is built, or before any grid exists for the
    grid optimizer. ``ConversionFactors`` says how to convert out of it, and the context
    holds that beside it. The entries of ``Units`` give the unit of each quantity.
    ``Units`` owns the system, the conversion and the entries.

    Args:
        name: ``"SI"``, ``"CGS"``, ``"custom"`` or ``"lattice"``. None when the case
            declares no system (``units: none``).
        symbols: The fundamental symbols of the system, for example
            ``{"length": "m", "time": "s"}``. Empty when there is no system.
        conversion_to_SI: The factors to SI of a custom system, which a physics needs to
            resolve constants. None for any other system.
        density_fluid: The named fluid that the density scale refers to, for the
            cavitation guard. None for no fluid.
        density_gauge: The authored free density scale. It is 1 unless the case states a
            number.
        temperature_gauge: The authored free temperature scale. It is 1 unless the case
            states one.
        validation: How strictly the startup normalization checks are enforced:
            ``"strict"``, ``"warn"`` or ``"off"``.
        tolerances: The errors that the checks and the grid derivation hold the run to.
    """

    name: str | None
    symbols: Mapping[str, str]
    conversion_to_SI: Mapping[str, float] | None  # noqa: N815
    density_fluid: str | None = None
    density_gauge: float = 1.0
    temperature_gauge: float = 1.0
    validation: ValidationMode = "warn"
    tolerances: ToleranceConfig = field(default_factory=ToleranceConfig)

    @property
    def si_factors(self) -> dict[str, float] | None:
        """The SI factors of the system, or ``None`` without a physical system."""
        return si_factors(self.name, self.conversion_to_SI)
