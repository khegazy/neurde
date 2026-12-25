# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
State the pressure of an ideal gas from the internal energy of a conserved state.

A conserved state has the energy and no temperature. The compressible gas and MHD compute
their pressure from it with this function. The file is separate from the two physics
because both read it. A state that has a temperature takes ``p = R rho T``
(``CompressibleFluids.ideal_gas_pressure``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


def pressure_from_internal_energy(
    internal_energy: Tensor, specific_heat_ratio: Tensor
) -> Tensor:
    """
    Return ``p = (gamma - 1) e``.

    Args:
        internal_energy: The internal energy per volume ``e``.
        specific_heat_ratio: ``gamma``, broadcastable to the energy.

    Returns:
        The pressure.
    """
    return (specific_heat_ratio - 1.0) * internal_energy
