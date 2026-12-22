# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Write the moment method that the mass populations over a density share.

A moment method gives the moment of a population at equilibrium from the variables and
the order. A population names its method in ``Population.moment``. A method that one
physics uses is in the class of that physics. ``density_moment`` is here because several
physics use it, and a physics inherits its code along one line.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


def density_moment(
    physics: object, variables: Mapping[str, Tensor], order: int
) -> Tensor:
    """
    Return the moment of a mass population: ``rho`` or ``rho u``.

    A physics takes it as a method, with ``density_moment = density_moment``.

    Args:
        physics: The physics that the method is bound to. The formula does not read it.
        variables: The observables, with ``density`` and, for order 1, ``velocity``.
        order: The order of the moment, 0 or 1.

    Returns:
        The density, shape ``(B, 1, *spatial)``, or the momentum density, with the
        components of the velocity.

    Raises:
        ValueError: If the order is not 0 or 1.
    """
    del physics
    match order:
        case 0:
            return variables["density"]
        case 1:
            return variables["density"] * variables["velocity"]
        case _:
            raise ValueError(f"density_moment has no order {order}")
