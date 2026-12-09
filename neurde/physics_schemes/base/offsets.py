# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The pressure reference check of a built physics.

The file holds ``check_reference_offsets``. It reads the offsets of the physics, rejects
a nonzero pressure offset under ``PressureConvention.ABSOLUTE``, and logs the pressure
reference diagnostic. It stores nothing.

It is a function over a built physics, in its own file, so that ``neurde.solver.base`` and
``neurde.solver.surrogate`` run the same check.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from neurde.physics_schemes.base.pressure import PressureConvention
from neurde.units.pressure_reference import emit_pressure_reference_diagnostics

if TYPE_CHECKING:
    from neurde.physics_schemes.base.physics import BasePhysics


def check_reference_offsets(physics: BasePhysics[Any]) -> None:
    """
    Check the pressure reference offsets of a physics and log the pressure diagnostic.

    The context already holds the offsets, because it asked the parameters for them before
    the physics existed. The function stores nothing. It reads
    :meth:`~neurde.physics_schemes.base.physics.BasePhysics.derived_reference_offsets`
    and logs the pressure reference diagnostic. The diagnostic states whether a
    ``FLUCTUATION`` physics has an ambient pressure level or a bare fluctuation. It logs
    once for each physics instance.

    A physics with ``pressure_convention`` ``ABSOLUTE`` must not set a nonzero pressure
    offset.

    Args:
        physics: The built physics. Its context supplies the unit system and the
            conversion factors, and its logger receives the diagnostic.

    Raises:
        ValueError: If the physics has ``pressure_convention`` ``ABSOLUTE`` and a nonzero
            pressure offset.
    """
    raw = physics.derived_reference_offsets(
        physics.context.units.system, physics.context.units.conversion
    )
    offsets = {var: value for var, (value, _prov) in raw.items()}
    if physics.pressure_convention is PressureConvention.ABSOLUTE and offsets.get(
        "pressure"
    ):
        raise ValueError(
            f"{type(physics).__name__} declares pressure_convention='absolute' but a "
            "nonzero pressure reference offset was set. Compressible pressure "
            "is absolute (zero offset); encode the ambient level via the IC/BC "
            "fields, not a p_ref offset."
        )
    pressure_provenance: str | None = None
    pressure_entry = raw.get("pressure")
    if pressure_entry is not None:
        pressure_provenance = pressure_entry[1]
    emit_pressure_reference_diagnostics(
        physics.logger,
        physics.context.units.system,
        physics=physics,
        provenance=pressure_provenance,
    )
