# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Building blocks for the tests of a finite-volume collide and of what a transport builds from it: a
`Kinetics` on D2Q16 at a given Prandtl number, no two cells alike in density and temperature,
and a carrier to hold populations.
"""

from __future__ import annotations

import torch
from neurde.fields import Fields
from neurde.solver.finite_volume.collision.collision import (
    FiniteVolumeCollision,
    Vacuum,
)
from neurde.solver.finite_volume.populations.kinetics import Kinetics
from tests.support.finite_volume import finite_volume_kinetics
from torch import Tensor

MU = 0.1
SPATIAL = (3, 2)


def collision_kinetics(prandtl: float = 0.71) -> Kinetics:
    return finite_volume_kinetics(
        parameters={
            "prandtl": prandtl,
            "specific_heat_ratio": 1.4,
            "dynamic_viscosity": MU,
            "R_specific": 1.0,
        }
    )


def collision_of(
    kinetics: Kinetics,
    *,
    vacuum: Vacuum | None = None,
) -> FiniteVolumeCollision:
    return FiniteVolumeCollision(kinetics.numeric, kinetics, vacuum=vacuum)


def collision_observables(kinetics: Kinetics) -> tuple[Tensor, Tensor]:
    """A density and a temperature field, ``(1, 1, *SPATIAL)``, no two cells alike."""
    dtype = kinetics.numeric.dtype
    generator = torch.Generator().manual_seed(11)
    rho = 0.5 + torch.rand((1, 1, *SPATIAL), generator=generator, dtype=dtype)
    T = 0.5 + torch.rand((1, 1, *SPATIAL), generator=generator, dtype=dtype)
    return rho, T


def collision_carrier(
    rho: Tensor,
    T: Tensor,
    dists: dict[str, Tensor],
    *,
    velocity: Tensor | None = None,
    **mesoscopic: Tensor,
) -> Fields:
    observables = {"density": rho, "temperature": T}
    if velocity is not None:
        observables["velocity"] = velocity
    return Fields.ephemeral(
        dists=dists,
        mesoscopic=mesoscopic,
        observables=observables,
    )


def collision_noise(like: Tensor, seed: int) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    return 0.1 * (torch.rand(like.shape, generator=generator, dtype=like.dtype) - 0.5)


def collision_tau(rho: Tensor, T: Tensor) -> Tensor:
    """
    The collision's tau written independently: ``mu / (R rho T)`` (Eq.

    84).
    """
    return MU / (rho * T)
