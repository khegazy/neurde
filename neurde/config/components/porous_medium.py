# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define PorousMediumConfig, the fluid volume fraction of each cell.

The block states the fraction as a uniform value or as a path to a rollout file that
records it. This file is separate because case_models embeds it and
:mod:`neurde.context.porous_medium` reads it.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator


class PorousMediumConfig(BaseModel):
    """
    The fluid fraction ``eps`` of each cell of a medium with unresolved grains.

    The grid does not resolve the grains of the medium. ``eps`` is ``1`` in open fluid
    and ``0`` in solid. The run has it as an observable (``porosity``). The closures of
    such a medium read it: the effective viscosity of ``bruggeman``, the drag law and the
    ``permeability`` calculator. A learned relaxation rate (``tau_net``) may read it as a
    feature.

    The block states either a uniform *value* or a *path* to a rollout file (HDF5 or
    ADIOS2) that records it. ``neurde.apps.coarse_grain`` writes such a file for a medium
    it averaged over the fluid. The grid of the file is the case's, so a coarser case
    coarse-grains the file first. The run reads the field once, at its first recorded
    time. The field is static, because nothing in a step writes it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    value: float | None = Field(default=None, gt=0.0, le=1.0)
    """A uniform porosity."""

    path: Path | None = None
    """The rollout file that records the porosity."""

    observable: str = "porosity"
    """The field of *path* that holds it."""

    @model_validator(mode="after")
    def _states_one_source(self) -> PorousMediumConfig:
        if (self.value is None) == (self.path is None):
            raise ValueError(
                "a porous medium states its porosity as a `value` or as a `path` to "
                "a file that records it, one of the two"
            )
        return self
