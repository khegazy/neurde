# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The tolerances that a run states on the errors of the lattice Boltzmann method.

``ToleranceConfig`` holds the compressibility and stability-margin errors that a case
accepts under ``units.tolerances``. It is separate because
``neurde.config.common.units``, ``UnitSystem``, ``optimal.py`` and ``validation.py`` read
the same numbers. It cannot sit in ``system.py``, which imports it, or in
``neurde.config``, without an import cycle.

Each tolerance is the error that a user accepts. The models of
:mod:`neurde.units.error_models` turn it into a bound on a lattice parameter. So the
checks of a run and the grid that its derivation chooses read the same numbers, and one
change moves both.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ToleranceConfig(BaseModel):
    """The errors that a case accepts, set under ``units.tolerances``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # The relative density variation that a flow is allowed to drive through its own
    # pressure, ``Ma^2 / 2``
    # (:func:`~neurde.units.error_models.compressibility_error`). The default 0.5 % is a
    # lattice Mach number of 0.1.
    compressibility: float = Field(default=0.005, gt=0.0, lt=1.0)

    # The fraction of the linearly stable speed that a flow is allowed to reach
    # (:func:`~neurde.units.error_models.bgk_stable_speed`). Linear stability is necessary
    # and not sufficient, because boundaries and nonlinear growth destabilize a flow that
    # it admits. So the margin is a choice. A value of 1 holds a flow to the limit itself.
    stability_margin: float = Field(default=0.5, gt=0.0, le=1.0)
