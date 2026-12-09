# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The pressure convention of a physics, and what the word "pressure" means in Neurde.

The file defines ``PressureConvention`` (absolute, fluctuation or none). It sits in the
lowest layer of ``scripts/layering.py``, because the physics, the units and the finite-volume
kinetics all read it.

"Pressure" names three things in Neurde. A component that reads the wrong one is wrong
without an error.

1. The **recorded** ``pressure`` observable (:meth:`BasePhysics.get_pressure`). A file
   holds it and a boundary prescribes it. Its meaning is the :class:`PressureConvention`
   of the physics. A quantity that divides by pressure or takes the ratio of two pressures
   reads it on a physics whose convention is ``ABSOLUTE``, which is the pressure of a gas.
   An isothermal fluid records a fluctuation about zero, and such a ratio has no meaning
   for it.
2. The pressure a **boundary prescribes**. It is an authored absolute pressure. The unit
   table turns it into the recorded pressure by subtracting ``p_ref``.
3. The **total** pressure of an MHD momentum flux. It is the gas pressure plus the
   magnetic pressure.

The decided convention is in ``docs/units/pressure-convention.qmd``, section "Pressure convention".
Pressure is absolute at every external interface and a fluctuation inside the solver.
``tests/contracts/test_pressure.py`` lists the modules that read the recorded observable.
"""

from __future__ import annotations

from enum import StrEnum


class PressureConvention(StrEnum):
    """The reference of a physics' recorded ``pressure``."""

    ABSOLUTE = "absolute"
    """
    The equation-of-state pressure: ``R rho T``, or the gas pressure of compressible MHD.

    No reference offset may be set.
    """
    FLUCTUATION = "fluctuation_referenced"
    """
    The pressure ``c^2 (rho - rho_0)``.

    It is zero at rest and negative below the reference density. The unit boundary alone
    attaches the ambient level ``p_ref``, when there is one.
    """
    NONE = "none"
    """The physics records no pressure, as shallow water and the isothermal MHD
    physics."""

    @property
    def recorded(self) -> str | None:
        """The convention that the rollout file and scale report state, or ``None``."""
        return None if self is PressureConvention.NONE else self.value
