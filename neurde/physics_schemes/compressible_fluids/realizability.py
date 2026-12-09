# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
State the flux, the wave speed and the admissible set of the compressible gas state.

The realizability limiter of the finite-volume solver reads them. The state is the three
conserved quantities that the populations carry in their declared moments (``density``,
``momentum``, ``energy_density``). The flux is the one of the Euler equations of an
ideal gas, whose kinetic closure the populations are.

The class is a separate file, so that the limiter depends on the contract in
:mod:`neurde.physics_schemes.base.realizability` and not on this physics. The physics
builds it only for the finite-volume solver.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import torch

from neurde.physics_schemes.base.realizability import Realizability, State

if TYPE_CHECKING:
    from torch import Tensor

    from neurde.physics_schemes.compressible_fluids.physics import CompressibleFluids


class GasRealizability(Realizability):
    """
    What the realizability limiter reads of a :class:`CompressibleFluids` state.

    A cell is realizable where its density is above the floor and its internal energy is above
    ``Cv rho`` times the floor. That is the energy of a gas at the temperature floor. The
    internal energy is the energy that the total energy leaves, ``E - |m|^2 / 2 rho``.

    The entropy is ``e rho^(-gamma)`` of that internal energy per volume. It is a function of the
    specific entropy ``log(e rho^(-gamma))`` up to a constant.

    Args:
        physics: The physics whose state the limiter reads. The class takes the parameters and
            the numeric floors from it.
    """

    entropy_relaxation = 0.05
    """
    The share of the MHD limiter, reused for the gas.

    The MHD limiter is :class:`~neurde.physics_schemes.compressible_mhd.realizability.MhdRealizability`.

    It matches a flow variation of a few per cent. At 0.05 the Sod, Lax, Shu-Osher, strong
    shock and isentropic vortex cases do not change to the digit
    (docs/kinetic-theory/compressible-mhd.qmd, "The limiter on the gas").
    """

    reflects = True

    def __init__(self, physics: CompressibleFluids) -> None:
        self.physics = physics

    def internal_energy(self, state: State) -> Tensor:
        """
        Return the internal energy per volume that the total energy leaves, unfloored.

        Args:
            state: The conserved state of the cells.

        Returns:
            The internal energy ``E - |m|^2 / 2 rho``, shape ``(B, 1, *spatial)``.
        """
        mass = self.physics.numeric.clamp_floor(state["density"])
        momentum = state["momentum_density"]
        return (
            state["energy_density"]
            - 0.5 * (momentum * momentum).sum(dim=1, keepdim=True) / mass
        )

    def pressure(self, state: State) -> Tensor:
        """
        Return the pressure of the state, ``(gamma - 1)`` times the internal energy.

        Args:
            state: The conserved state of the cells.

        Returns:
            The pressure, shape ``(B, 1, *spatial)``.
        """
        return (
            self.physics.physics_parameters.specific_heat_ratio - 1.0
        ) * self.internal_energy(state)

    @override
    def mirror(self, state: State, axis: int) -> dict[str, Tensor]:
        momentum = state["momentum_density"].clone()
        momentum[:, axis] = -momentum[:, axis]
        return {**state, "momentum_density": momentum}

    @override
    def flux(self, state: State, axis: int) -> dict[str, Tensor]:
        momentum, energy = state["momentum_density"], state["energy_density"]
        along = momentum[:, axis : axis + 1] / self.physics.numeric.clamp_floor(
            state["density"]
        )
        pressure = self.pressure(state)
        diagonal = torch.zeros_like(momentum)
        diagonal[:, axis] = 1.0
        return {
            "density": momentum[:, axis : axis + 1],
            "momentum_density": momentum * along + pressure * diagonal,
            "energy_density": (energy + pressure) * along,
        }

    @override
    def speed(self, state: State, axis: int) -> Tensor:
        """Return the speed ``|u_a| + c``, the transport speed plus the sound speed."""
        numeric = self.physics.numeric
        mass = numeric.clamp_floor(state["density"])
        sound = torch.sqrt(
            self.physics.physics_parameters.specific_heat_ratio
            * numeric.clamp_floor(self.pressure(state))
            / mass
        )
        return state["momentum_density"][:, axis : axis + 1].abs() / mass + sound

    @override
    def admissible(self, state: State) -> Tensor:
        numeric = self.physics.numeric
        floor = numeric.floor * (1.0 + 8.0 * numeric.eps)
        return (state["density"] >= numeric.floor) & (
            self.internal_energy(state)
            > floor * self.physics.physics_parameters.Cv * state["density"]
        )

    @override
    def entropy(self, state: State) -> Tensor:
        numeric = self.physics.numeric
        return (
            numeric.clamp_floor(self.internal_energy(state))
            * numeric.clamp_floor(state["density"])
            ** -self.physics.physics_parameters.specific_heat_ratio
        )
