# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The Grad population contracts and the node frame that the transforms share.

``GradPopulationContract`` names the moment-preservation contract of a Grad population:
``F`` to order 3 and ``G`` to order 2. ``NodeFrame`` bundles the bulk velocity and
the temperature of a gauge. The Hermite transforms, the physics classes
and the walls all import both types, so they sit below every one of those importers.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import torch

Tensor = torch.Tensor


class GradPopulationContract(StrEnum):
    """
    The Grad moment-preservation contract that a population is reconstructed under.

    A contract also names the velocity set that a population lives on
    (:meth:`~neurde.solver.finite_volume.populations.population_map.PopulationLatticeMap.for_contract`).

    Attributes:
        F: The mass population. It keeps the moments up to total Hermite order 3 and
            carries a heat flux.
        G: The energy population. It keeps the moments up to total Hermite order 2.
    """

    F = "f"
    G = "g"

    @property
    def order(self) -> int:
        """The total moment order that the contract preserves."""
        return 3 if self is GradPopulationContract.F else 2


@dataclass(frozen=True, slots=True)
class NodeFrame:
    """
    The bulk velocity and temperature that define the nodes of a gauge.

    Args:
        velocity: The bulk velocity, in the live layout ``(B, D, *spatial)``.
        temperature: The temperature, in the live layout ``(B, 1, *spatial)``.
    """

    velocity: Tensor
    temperature: Tensor
