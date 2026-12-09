# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The diagnostics of the ``p_ref`` that a fluctuation-referenced pressure carries.

Weakly compressible runs attach a physical ambient level through the normalization
affine offset. The precedence is::

    config ``p_ref`` > IC pressure mean > gas equation of state

The gas equation of state applies when the case states ``gas_temperature``: the
reference pressure is then ``rho R T`` of the gas that ``fluid`` or ``molar_mass`` names.

The file is separate from the physics because the log of what the run resolved reads the
unit system and the physics together, and ``neurde.units`` sits below the physics.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from neurde.physics_schemes.base.pressure import PressureConvention
from neurde.units.system import UnitSystem

if TYPE_CHECKING:
    from neurde.logging import NeurdeProcessLog
    from neurde.physics_schemes.base.physics import BasePhysics


def emit_pressure_reference_diagnostics(
    logger: NeurdeProcessLog,
    units: UnitSystem,
    *,
    physics: BasePhysics[Any],
    provenance: str | None = None,
) -> None:
    """
    Log once per physics instance whether a physical ``p_ref`` offset engaged.

    The function logs for a ``FLUCTUATION`` ``pressure_convention`` only. A resolved
    ``p_ref`` logs an info line when ``provenance`` is ``"config"`` and a warning when
    the code derived it automatically. It logs nothing when the provenance is
    ``"ic_rest_state"`` or ``None``. A lattice run without a reference gets an info
    line. A physical run without a resolved reference gets a warning with the
    remediation hint of the physics.

    Args:
        logger: The process log to write to.
        units: The unit system of the run.
        physics: The physics whose pressure reference the function reports.
        provenance: Where ``p_ref`` came from, or None when unknown.
    """
    if physics.pressure_convention is not PressureConvention.FLUCTUATION:
        return
    if physics.pressure_reference_logged:
        return
    physics.pressure_reference_logged = True

    p_ref = physics.pressure_reference
    if p_ref is not None:
        if provenance == "config":
            logger.info(f"pressure reference p_ref = {p_ref:.6g} (config)")
        elif provenance not in (None, "ic_rest_state"):
            logger.warning(
                f"pressure reference p_ref = {p_ref:.6g} auto-derived "
                f"({provenance}); set parameters.p_ref to pin it."
            )
        return

    if units.name in (None, "lattice"):
        logger.info(
            "No pressure reference (lattice run): the recorded "
            "'pressure' is the fluctuation cs^2*(rho - rho0)."
        )
        return

    logger.warning(
        f"No pressure reference resolved for this {units.name} run: the "
        "recorded 'pressure' is a FLUCTUATION about an unnamed ambient, "
        "not an absolute pressure, despite being in physical units. "
        f"{physics.absent_pressure_reference_hint}"
    )


__all__ = [
    "emit_pressure_reference_diagnostics",
]
