# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The continuum sources a finite-volume step staged, and the moment shift they cause.

The file holds :class:`StagedForce` and the ``TRANSFORM_HALF_STEP`` table. The step
advects the transformed populations, and the observables recovered from them are short by the
momentum and energy of the staged source. ``StagedForce.shift`` states that shortfall.

It is a separate file because the solver, the transport base and the DUGKS face pass import
it. They need the source and its shift. The staging module imports the source kernels and
the step scratch, and the face pass does not depend on it.

The method is [@Kallikounis2022, Sec. II B, Eqs. 6-9]. The populations a step advects are
``phi - (dt/2)(Omega + S)`` at a cell [@Kallikounis2022, Eq. 39]. At a face they are the interface's half of that.
:meth:`StagedForce.shift` turns the source into the
:class:`~neurde.solver.finite_volume.populations.kinetics.ForceShift` that
:meth:`~neurde.solver.finite_volume.populations.kinetics.Kinetics.conserved_from_pops` adds back.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

import torch

from neurde.physics_schemes.base.moment_source import HALF
from neurde.solver.finite_volume.populations.kinetics import ForceShift, ResponseTurn

Tensor = torch.Tensor

# The part of the step by which the transformed populations differ from the physical
# ones, per place: ``phi~ = phi - (dt/2)(Omega + S)`` at a cell, and at an interface
# ``phi_bar = phi - (h/2)(Omega + S)`` with ``h = dt/2``.
TRANSFORM_HALF_STEP = {"cell": HALF, "face": HALF / 2}


@dataclass(frozen=True)
class StagedForce:
    """
    The continuum sources a step staged, at a cell or averaged to a face.

    Args:
        dt: The step over which the sources act.
        acceleration: The acceleration ``F / rho``. ``None`` when there is no force.
        energy: The energy-density source. ``None`` when there is none.
        response: The acceleration response, where the physics' own source follows the
            velocity. ``None`` otherwise.
        reference_velocity: The velocity at which the source was staged, where the source
            follows the velocity.
        zeroth: The rates of the moments that are the plain sum of a population, by name.
    """

    dt: float
    acceleration: Tensor | None = None
    energy: Tensor | None = None
    response: Tensor | None = None
    reference_velocity: Tensor | None = None
    zeroth: Mapping[str, Tensor] = field(default_factory=dict)

    def shift(self, at: Literal["cell", "face"]) -> ForceShift:
        """
        Turn the staged sources into the shift of the transformed moments.

        Args:
            at: The place of the populations, ``"cell"`` or ``"face"``.

        Returns:
            The velocity, energy, response turn and zeroth part that the recovery adds back.
        """
        part = TRANSFORM_HALF_STEP[at] * self.dt
        return ForceShift(
            velocity=None if self.acceleration is None else self.acceleration * part,
            energy=None if self.energy is None else self.energy * part,
            turn=self.turn(part) if at == "cell" else None,
            zeroth_part=part if self.zeroth else None,
        )

    def turn(self, part: float) -> ResponseTurn | None:
        """
        Return the velocity shift as a function of the velocity it is recovered at.

        The result is ``None`` where the staged source does not depend on that velocity.
        Otherwise ``u = u~ + part (a_staged + K (u - u_staged))``. The increment excludes
        the acceleration that the response already brought at the staged velocity.

        Args:
            part: The fraction of the step by which the transformed populations differ.

        Returns:
            The response turn, or ``None``.
        """
        response, staged, reference = (
            self.response,
            self.acceleration,
            self.reference_velocity,
        )
        if response is None or staged is None or reference is None:
            return None
        brought = (response * reference.unsqueeze(1)).sum(dim=2)
        return ResponseTurn(response=response, increment=staged - brought, part=part)
