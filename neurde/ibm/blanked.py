# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The blanked interior of an immersed obstacle, held as an inactive reservoir.

The file builds the fixed region of a blanked obstacle and refreshes it when the
obstacle moves. It also returns the mass of the blanked cells to the fluid, overwrites
their observables and resets their populations to equilibrium.

The LBM and finite-volume manager subclasses and the finite-volume solver import these functions. The file
is separate because the two solver families share the code and ``neurde.ibm`` sits below
them. The functions take the manager as an argument and need no solver internals.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from neurde.config.common.walls import WallConditionConfig
from neurde.fields import Fields
from neurde.ibm.fixed_region import (
    FixedEquilibriumRegion,
    resolve_fixed_region_observables,
    velocity_write_tensor,
)
from neurde.ibm.markers import rigid_rotation_velocity_field
from neurde.obstacles.immersed import ContinuumIBMObstacle
from neurde.utils.cell_set import write_masked_cells

if TYPE_CHECKING:
    from neurde.ibm.manager import ContinuumIBMManager
    from neurde.kinetic.populations import FiniteVolumePopulationModel
    from neurde.physics_schemes.common.capabilities import GasThermodynamics
    from neurde.solver.base import BaseSolver

_WALL_TEMPERATURE_THERMAL = ("isothermal", "hybrid_dirichlet")


def make_blanked_fixed_region(
    mgr: ContinuumIBMManager,
    obstacle: ContinuumIBMObstacle,
    *,
    solver: BaseSolver,
) -> FixedEquilibriumRegion:
    """
    Build the fixed region that holds the deep interior of a blanked obstacle.

    The region is a reservoir with fixed ``(ρ, u, T)``. The surface markers of the
    obstacle stay live. The mask is the deep interior at ``blanked_shrink``. If that
    mask is empty and the shrink is positive, the mask is the full solid.

    The density and the temperature come from ``resolve_fixed_region_observables``. The
    obstacle gives the temperature when its thermal mode is ``isothermal`` or
    ``hybrid_dirichlet``. A missing density becomes 1. A manager without an energy
    population holds no temperature, because the physics gives it as a function of the
    mass. Otherwise a missing temperature becomes 1.

    Args:
        mgr: The manager that owns the obstacle. It gives the mass observable, the masks
            and the numeric settings.
        obstacle: The obstacle with a blanked interior.
        solver: The solver. It gives the initial conditions and the reference state of
            the physics.

    Returns:
        The fixed equilibrium region of the obstacle.
    """
    mask = obstacle.geometry.interior_mask(obstacle.ibm.blanked_shrink)
    if not bool(mask.any()) and obstacle.ibm.blanked_shrink > 0:
        mask = obstacle.geometry.mask
    spec = WallConditionConfig(
        type="fixed_equilibrium",
        temperature=(
            obstacle.prescribed_temperature
            if obstacle.ibm.thermal in _WALL_TEMPERATURE_THERMAL
            else None
        ),
    )
    density, temperature, _ = resolve_fixed_region_observables(
        solver, spec, mass_observable=mgr.mass_observable
    )
    if density is None:
        density = 1.0
    if not mgr.supports_energy_ibm:
        # No energy population: the temperature is the physics' function of the mass,
        # not something the reservoir holds.
        temperature = None
    elif temperature is None:
        temperature = 1.0
    velocity = blanked_velocity_field(mgr, obstacle)
    return FixedEquilibriumRegion(
        mask=mask,
        device=mgr.numeric.device,
        dtype=mgr.numeric.dtype,
        mass_observable=mgr.mass_observable,
        energy=mgr.energy_label,
        density=density,
        temperature=temperature,
        velocity=velocity,
    )


def refresh_blanked_region_mask_and_velocity(
    mgr: ContinuumIBMManager,
    obstacle: ContinuumIBMObstacle,
) -> None:
    """
    Update the mask and the rigid velocity of a blanked region after the geometry moves.

    The function does nothing when the interior of the obstacle is not ``blanked`` or
    the obstacle has no fixed region. Otherwise it replaces ``obstacle.fixed_region``
    with a copy that has the new mask and velocity.

    Args:
        mgr: The manager that owns the obstacle.
        obstacle: The obstacle whose geometry or pose changed.
    """
    region = obstacle.fixed_region
    if obstacle.ibm.interior != "blanked" or region is None:
        return
    mask = obstacle.geometry.interior_mask(obstacle.ibm.blanked_shrink)
    if not bool(mask.any()) and obstacle.ibm.blanked_shrink > 0:
        mask = obstacle.geometry.mask
    obstacle.fixed_region = replace(
        region, mask=mask, velocity=blanked_velocity_field(mgr, obstacle)
    )


def blanked_velocity_field(
    mgr: ContinuumIBMManager,
    obstacle: ContinuumIBMObstacle,
) -> float | list[float] | Tensor:
    """
    Return the velocity of the blanked reservoir of an obstacle.

    The velocity is the wall velocity of the obstacle plus the rigid rotation ``ω × r``
    about the rotation center of its geometry. An obstacle with no angular velocity has
    no rotation term.

    Args:
        mgr: The manager that owns the obstacle. It gives the device and the dtype.
        obstacle: The obstacle. Its ``wall_velocity`` and ``angular_velocity`` set the
            velocity.

    Returns:
        The wall velocity alone when the obstacle has no angular velocity. It is the
        float 0 when the wall velocity is unset or zero, and a list with one float for
        each component otherwise. With an angular velocity, a tensor of shape
        ``(D, *spatial)``.
    """
    geom = obstacle.geometry
    grid = tuple(geom.spatial_grid)
    dim = len(grid)
    device = mgr.numeric.device
    dtype = mgr.numeric.dtype

    u_trans = _blanked_velocity_spec(obstacle.wall_velocity)
    omega = obstacle.angular_velocity
    if omega is None:
        return u_trans

    center = geom.rotation_center()
    u_rot = rigid_rotation_velocity_field(
        spatial_grid=grid,
        center=center,
        omega=omega,
        device=device,
        dtype=dtype,
    )
    if isinstance(u_trans, (float, int)):
        if u_trans == 0.0:
            return u_rot
        return u_rot + u_trans
    if isinstance(u_trans, list):
        t = torch.as_tensor(u_trans, device=device, dtype=dtype).reshape(
            dim, *([1] * dim)
        )
        return u_rot + t
    return u_rot


def _blanked_velocity_spec(
    prescribed: Tensor | Sequence[float] | None,
) -> float | list[float] | Tensor:
    if prescribed is None:
        return 0.0
    u = torch.as_tensor(prescribed).reshape(-1)
    if u.numel() == 0 or float(u.abs().max()) == 0.0:
        return 0.0
    return [float(u[i].item()) for i in range(u.numel())]


def return_blanked_mass_to_fluid_observables(
    mgr: ContinuumIBMManager,
    fields: Fields,
    *,
    solid_mask: Tensor,
    rho_target: float,
) -> None:
    """
    Return the blanked mass above the target density to the fluid interface shell.

    The mass is the sum of ``ρ − ρ_t`` over the blanked cells, with ``ρ_t`` the target
    density. The function adds it evenly to the cells of the shell. Call it before the
    blanked overwrite.

    The velocity and the temperature of the shell stay as they are, which is the
    specific-energy path. A nonfinite density in the solid, left by the finite-volume or
    Grad step, becomes ``ρ_t``. This keeps a NaN from reaching the shell, and the
    function writes it whether or not mass returns. A nonfinite density in the fluid
    stays, so that the trial gate sees it. The function changes nothing when the fields
    have no mass observable. It returns the mass only when the total excess is at least
    ``numeric.eps``.

    Args:
        mgr: The manager that owns the obstacles. It gives the mass observable and the
            interface mask.
        fields: The fields of the step. The function updates the mass observable in
            place.
        solid_mask: Boolean mask of the blanked cells on the spatial grid.
        rho_target: The density ``ρ_t`` that the blanked cells are overwritten with, in
            the units of the solver.
    """
    observables = fields.observables
    density = observables.get(mgr.mass_observable)
    if density is None:
        return
    solid = solid_mask.reshape(1, 1, *solid_mask.shape)
    # FV/Grad can leave nonfinite observables in the solid; never let that poison the
    # fluid shell via mass return (Σ excess becomes NaN → whole field NaN).
    density_safe = torch.where(solid & ~torch.isfinite(density), rho_target, density)
    observables[mgr.mass_observable] = density_safe
    excess = torch.where(solid, density_safe - rho_target, 0.0)
    reduce_dims = tuple(range(2, density.ndim))
    total_excess = excess.sum(dim=reduce_dims, keepdim=True)
    if float(total_excess.abs().max()) < mgr.numeric.eps:
        return
    shell = mgr.numeric.tensor(mgr.fluid_interface_mask(solid_mask)).reshape(
        1, 1, *solid_mask.shape
    )
    wsum = mgr.numeric.clamp_eps(shell.sum(dim=reduce_dims, keepdim=True))
    observables[mgr.mass_observable] = density_safe + shell * (total_excess / wsum)


def apply_blanked_observables(
    region: FixedEquilibriumRegion,
    fields: Fields,
    *,
    physics: GasThermodynamics | None,
    mass_observable: str,
    solver: BaseSolver | None = None,
) -> None:
    """
    Overwrite the observables of the blanked cells with the observables of the region.

    The function writes the velocity, the temperature and the mass observable on the
    cells of ``region.mask``. It skips a temperature or a density that is ``None`` in
    the region. If ``physics`` is given and the velocity and the temperature exist, it
    then recomputes the specific energy and the pressure. It does nothing when the mask
    is empty.

    Args:
        region: The fixed region of a blanked obstacle.
        fields: The fields of the step. The function updates the observables in place.
        physics: The thermodynamics of the gas, which gives the energy from the
            temperature. ``None`` for a physics with none. Then the specific energy and
            the pressure stay as they are.
        mass_observable: The key of the mass observable that the density of the region overwrites.
        solver: The solver that maps the physical values of the region into the lattice
            frame. ``None`` uses them as they are, on the device and in the dtype of the
            region.
    """
    mask = region.mask
    if not bool(mask.any()):
        return

    observables = fields.observables

    def _observable(key: str, value: float | Tensor) -> float | Tensor:
        if solver is None:
            if isinstance(value, Tensor):
                return value.to(device=region.device, dtype=region.dtype)
            return value
        return solver.scalar_to(key, value)

    if "velocity" in observables:
        u_field = observables["velocity"]
        u_write = velocity_write_tensor(
            region.velocity,
            field=u_field,
            normalize_component=lambda v: _observable("velocity", v),
        )
        observables["velocity"] = write_masked_cells(u_field, mask, u_write)
    if region.temperature is not None and "temperature" in observables:
        observables["temperature"] = write_masked_cells(
            observables["temperature"],
            mask,
            _observable("temperature", region.temperature),
        )
    if region.density is not None and mass_observable in observables:
        observables[mass_observable] = write_masked_cells(
            observables[mass_observable],
            mask,
            _observable(mass_observable, region.density),
        )
    velocity = observables.get("velocity")
    temperature = observables.get("temperature")
    if physics is not None and velocity is not None and temperature is not None:
        energy = physics.get_specific_energy(velocity, temperature)
        if "specific_energy" in observables:
            observables["specific_energy"] = write_masked_cells(
                observables["specific_energy"],
                mask,
                energy,
            )
        else:
            observables["specific_energy"] = energy
        if "pressure" in observables:
            observables["pressure"] = physics.get_pressure(observables)


def apply_blanked_populations_from_equilibrium(
    fields: Fields,
    *,
    populations: FiniteVolumePopulationModel,
    solid_mask: Tensor,
) -> None:
    """
    Reset the blanked populations to their equilibria after an observable overwrite.

    The finite-volume solver ``compute_equilibrium_populations`` refreshes the equilibria only.
    Without this write, the Grad-transformed populations in the solid stay negative and
    trip :meth:`~neurde.solver.finite_volume.timestepping.policy.FiniteVolumeTimeStepping.bad_state_mask`.
    The LBM blanked path already overwrites the populations through
    ``FixedEquilibriumRegion.apply``.

    Args:
        fields: The fields of the step. The function updates the populations in place.
        populations: The population model. It gives the label and the equilibrium label
            of each population.
        solid_mask: Boolean mask of the blanked cells on the spatial grid.

    Raises:
        KeyError: If the equilibrium of a population is not in ``fields.dists``.
    """
    if not bool(solid_mask.any()):
        return
    dists = fields.dists
    for population in populations.populations:
        if population.equilibrium not in dists:
            raise KeyError(
                f"blanked population overwrite requires fields.dists[{population.equilibrium!r}]"
            )
    for population in populations.populations:
        if population.label in dists:
            dists[population.label] = write_masked_cells(
                dists[population.label], solid_mask, dists[population.equilibrium]
            )


__all__ = [
    "apply_blanked_observables",
    "apply_blanked_populations_from_equilibrium",
    "make_blanked_fixed_region",
    "refresh_blanked_region_mask_and_velocity",
    "return_blanked_mass_to_fluid_observables",
]
