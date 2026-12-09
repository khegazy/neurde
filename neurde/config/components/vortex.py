# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define IsentropicVortexIC, the ``initial_conditions`` block of an isentropic vortex.

The block holds the strength, radius and center of the vortex and the boost velocity of
the carrying flow. This file is separate because the initializer and the exact solution
both read it, and it is public API (:mod:`neurde.public`).

A case states the vortex in its ``initial_conditions``::

    initial_conditions:
      density: 1.0           # the flow it is carried in
      pressure: 1.0
      strength: 5.0          # beta, in units of sqrt(p / rho)
      radius: 1.0            # the core
      center: [0.5, 0.5]     # as fractions of the domain's lengths, in the first two axes
      boost: [1.0, 1.0]      # the velocity of the flow, one component per axis

The vortex turns in the plane of the first two axes and is uniform along a third. The
initializer that paints it (:mod:`neurde.initialization.vortex`) and the exact solution
(:mod:`neurde.reference.vortex`) both read this block.
"""

from __future__ import annotations

from pydantic import Field, model_validator

from neurde.config.components.initial_conditions import InitialConditions


class IsentropicVortexIC(InitialConditions):
    """A vortex of strength ``strength`` and core ``radius`` in a uniform flow."""

    strength: float = 5.0
    """
    The strength ``beta`` of Shu's vortex (ICASE 98-32).

    It is in units of the isothermal speed of sound ``sqrt(p / rho)`` of the flow. The
    speed at ``r = radius`` is ``beta / (2 pi) sqrt(p / rho)``. It is the largest speed of
    the vortex.
    """
    # The core radius of the vortex, in the length units of the case, the same as the
    # cell centres.
    radius: float = Field(default=1.0, gt=0.0)
    # The center of the vortex in the first two axes, as fractions of the lengths of the
    # domain.
    center: tuple[float, float] = (0.5, 0.5)
    # The velocity of the carrying flow, one component per axis, in the case's units. It
    # has at least two components, and an axis beyond them is at rest.
    boost: tuple[float, ...]

    @model_validator(mode="after")
    def _the_flow_it_is_in_is_stated(self) -> IsentropicVortexIC:
        if self.density is None or self.pressure is None:
            raise ValueError("an isentropic vortex states the density and pressure")
        if len(self.boost) < 2:
            raise ValueError("an isentropic vortex turns in a plane: boost has 2+ axes")
        return self


__all__ = ["IsentropicVortexIC"]
