# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The limits that a synthesized homogeneous isotropic turbulence state must meet.

The serial initializer reads the numbers of the state off the whole grid. The
distributed initializer reduces them over the ranks. Both hand the numbers to the
function in this file, so one set of limits holds on one rank and on several. The file
imports no library of the multi-rank path, so the serial path never loads ``mpi4py``.
"""

from __future__ import annotations

from collections.abc import Sequence

# The largest modulus of a mode of div(u). The transform is the unnormalized DFT.
DIVERGENCE_LIMIT = 1e-8
# The relative departure of the kinetic energy from the target.
ENERGY_LIMIT = 1e-10
# The largest mean of a velocity component.
MEAN_LIMIT = 1e-10
# The relative departure of the rms of a component from the target of an isotropic field.
ISOTROPY_LIMIT = 0.15


def check_synthesized_state(
    *,
    max_divergence: float,
    kinetic_energy: float,
    kinetic_target: float,
    mean_velocity: Sequence[float],
    component_rms: Sequence[float],
    target_rms: float,
    min_density: float,
) -> None:
    """
    Check that the velocity and the density of a synthesized state are sound.

    The velocity must be divergence free, have the target kinetic energy and no mean, and
    be isotropic. The density must be positive. Every number is a reduction over the
    whole grid, so every rank that calls the function sees the same numbers and raises
    the same error.

    Args:
        max_divergence: The largest modulus of a mode of ``div(u)``, with the unnormalized
            DFT.
        kinetic_energy: The mean kinetic energy per unit mass of the field.
        kinetic_target: The kinetic energy that the case states.
        mean_velocity: The mean of each velocity component.
        component_rms: The rms of each velocity component.
        target_rms: The rms that each component has in an isotropic field of the target
            energy.
        min_density: The least density of the field.

    Raises:
        ValueError: If the field is not divergence free, misses the kinetic energy, has a
            mean, is anisotropic, or has a density that is not positive.
    """
    if max_divergence >= DIVERGENCE_LIMIT:
        raise ValueError(
            f"Velocity field not divergence-free: max|div_hat| = {max_divergence:.2e}. "
            "This indicates a bug in the Rogallo synthesis."
        )
    if abs(kinetic_energy - kinetic_target) / kinetic_target >= ENERGY_LIMIT:
        raise ValueError(
            f"Kinetic energy mismatch: K = {kinetic_energy:.6e}, "
            f"target = {kinetic_target:.6e}"
        )
    for component, mean in enumerate(mean_velocity):
        if abs(mean) >= MEAN_LIMIT:
            raise ValueError(
                f"Non-zero mean velocity in component {component}: "
                f"<u_{component}> = {mean:.2e}"
            )
    for component, rms in enumerate(component_rms):
        anisotropy = abs(rms - target_rms) / target_rms
        if anisotropy >= ISOTROPY_LIMIT:
            raise ValueError(
                f"Velocity field anisotropy in component {component}: "
                f"u_rms_{component} = {rms:.4e}, target = {target_rms:.4e}, "
                f"relative difference = {anisotropy:.2%}"
            )
    if min_density <= 0.0:
        raise ValueError(
            f"Negative density detected: min(rho) = {min_density:.6e}. "
            "Mach number may be too high for the isothermal equation of state."
        )
