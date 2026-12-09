# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The time scale of each population as the lattice step reads it off a physics.

The oracle is ``tau = 1/2 + max(t, eps)`` for the viscous time ``t`` that
``viscous_times`` states. It applies no closure and no stabilizer. The collide step of
the solver applies the same floor (`neurde/solver/lbm/collide_step.py`), and a test of
the step holds the two together.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from neurde.units.relaxation import floor_viscous_time, time_scale_of

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.physics_schemes.base.physics import BasePhysics
    from torch import Tensor


def lattice_time_scales(
    physics: BasePhysics[Any], observables: Mapping[str, Tensor]
) -> dict[str, Tensor]:
    """
    Return the time scale ``tau`` of each population before any closure or stabilizer.

    Args:
        physics: The physics that states the viscous times.
        observables: The observables at which the times are read.

    Returns:
        ``tau = 1/2 + max(t, eps)``, by population label.
    """
    times = physics.viscous_times(observables, **physics.lattice_step())
    return {
        label: time_scale_of(floor_viscous_time(time, physics.numeric.eps))
        for label, time in times.items()
    }
