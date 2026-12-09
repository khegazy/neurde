# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
State the flux, the wave speed and the admissible set of the compressible MHD state.

The realizability limiter of the finite-volume solver reads them. The state is the five
conserved quantities that the populations carry in their zeroth moment (``density``,
``momentum``, ``energy_density``, ``magnetic_field``, ``psi``). The flux is the one that
their equilibria carry in their first moment
(:mod:`neurde.equilibrium_closures.numeric.linear_flux`). It is ideal MHD with the
generalized Lagrange multiplier cleaning of the field [@Dedner2002] and the energy
of ``psi`` [@Tomida2026].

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

    from neurde.physics_schemes.compressible_mhd.physics import CompressibleMhd


class MhdRealizability(Realizability):
    """
    What the realizability limiter reads of a :class:`CompressibleMhd` state.

    A cell is realizable where its density is above the floor. Its internal energy must also be
    at least ``internal_energy_share`` of the total energy. The internal energy is the energy
    that the total energy leaves, ``E - rho |u|^2 / 2 - |B|^2 / 2 - psi^2 / 2 c_h^2``. Below the
    share the pressure is a small difference of large energies, and noise.

    The entropy is ``e rho^(-gamma)`` of that internal energy per volume.

    Args:
        physics: The physics whose state the limiter reads. The class takes the parameters and
            the numeric floors from it.
    """

    entropy_relaxation = 0.05
    """
    The share was measured on two benchmarks (docs/kinetic-theory/compressible-mhd.qmd).

    The sine-wave shock bench has Mach 8 and 12 on 256 by 16 cells. The Orszag-Tang
    vortex has Mach 1 and 3 on 256 by 256 cells. From 0.01 to 0.05 the errors are the
    same. The vortex at Mach 1 is unchanged to the digit, where a share of zero costs it
    a factor of four.
    """

    def __init__(self, physics: CompressibleMhd) -> None:
        self.physics = physics

    def internal_energy(self, state: State) -> Tensor:
        """
        Return the internal energy per volume that the total energy leaves, unfloored.

        Args:
            state: The conserved state of the cells.

        Returns:
            The internal energy, shape ``(B, 1, *spatial)``.
        """
        parameters = self.physics.physics_parameters
        mass = self.physics.numeric.clamp_floor(state["density"])
        momentum, magnetic = state["momentum_density"], state["magnetic_field"]
        return (
            state["energy_density"]
            - 0.5 * (momentum * momentum).sum(dim=1, keepdim=True) / mass
            - 0.5 * (magnetic * magnetic).sum(dim=1, keepdim=True)
            - parameters.psi_energy_factor * state["psi"] * state["psi"]
        )

    @override
    def flux(self, state: State, axis: int) -> dict[str, Tensor]:
        density, momentum = state["density"], state["momentum_density"]
        magnetic, psi = state["magnetic_field"], state["psi"]
        energy = state["energy_density"]
        parameters = self.physics.physics_parameters
        internal = self.physics.numeric.clamp_floor(self.internal_energy(state))
        pressure = (parameters.specific_heat_ratio - 1.0) * internal
        velocity = momentum / self.physics.numeric.clamp_floor(density)
        magnetic_energy = 0.5 * (magnetic * magnetic).sum(dim=1, keepdim=True)
        along_u = velocity[:, axis : axis + 1]
        along_b = magnetic[:, axis : axis + 1]
        induction = (velocity * magnetic).sum(dim=1, keepdim=True)
        diagonal = torch.zeros_like(momentum)
        diagonal[:, axis] = 1.0
        return {
            "density": momentum[:, axis : axis + 1],
            "momentum_density": momentum * along_u
            + (pressure + magnetic_energy) * diagonal
            - magnetic * along_b,
            "energy_density": (
                energy
                - parameters.psi_energy_factor * psi * psi
                + pressure
                + magnetic_energy
            )
            * along_u
            - along_b * induction
            + psi * along_b,
            "magnetic_field": magnetic * along_u - velocity * along_b + psi * diagonal,
            "psi": parameters.cleaning_speed * parameters.cleaning_speed * along_b,
        }

    @override
    def speed(self, state: State, axis: int) -> Tensor:
        """
        Return the speed ``|u_a| + max(c_f, c_h)`` along an axis.

        The speed ``c_f`` is the fast magnetosonic speed along the axis. The speed ``c_h`` is the
        speed of the cleaning waves.

        Args:
            state: The conserved state of the cells.
            axis: The spatial axis of the speed.

        Returns:
            The speed, shape ``(B, 1, *spatial)``.
        """
        parameters = self.physics.physics_parameters
        mass = self.physics.numeric.clamp_floor(state["density"])
        magnetic = state["magnetic_field"]
        internal = self.physics.numeric.clamp_floor(self.internal_energy(state))
        sound_squared = (
            parameters.specific_heat_ratio
            * (parameters.specific_heat_ratio - 1.0)
            * internal
            / mass
        )
        alfven_squared = (magnetic * magnetic).sum(dim=1, keepdim=True) / mass
        along_squared = magnetic[:, axis : axis + 1] ** 2 / mass
        total = sound_squared + alfven_squared
        fast = torch.sqrt(
            0.5
            * (
                total
                + torch.sqrt(
                    torch.clamp(
                        total * total - 4.0 * sound_squared * along_squared, min=0.0
                    )
                )
            )
        )
        return state["momentum_density"][
            :, axis : axis + 1
        ].abs() / mass + torch.maximum(fast, parameters.cleaning_speed)

    @override
    def admissible(self, state: State) -> Tensor:
        return (state["density"] >= self.physics.numeric.floor) & (
            self.internal_energy(state)
            >= self.physics.physics_parameters.internal_energy_share
            * state["energy_density"]
        )

    @override
    def entropy(self, state: State) -> Tensor:
        numeric = self.physics.numeric
        return (
            numeric.clamp_floor(self.internal_energy(state))
            * numeric.clamp_floor(state["density"])
            ** -self.physics.physics_parameters.specific_heat_ratio
        )
