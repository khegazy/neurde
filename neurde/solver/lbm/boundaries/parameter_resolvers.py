# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Strict reads of physics parameters for LBM domain boundaries.

A domain condition must not guess a transport or thermodynamic constant with
``getattr(..., None)`` or ``Mapping.get(..., default)``. The helpers here read the typed
parameters of the compressible physics. They raise an error that names the reader when
the run's physics is another.

The characteristic, inlet, pressure outlet, Robin and wall conditions under ``domain/``
import these helpers. One file gives them one error contract and one way to read each
constant.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from neurde.physics_schemes.compressible_fluids.parameters import (
    CompressibleFluidsPhysicsParameters,
)

if TYPE_CHECKING:
    from neurde.lattice.lattice import Lattice
    from neurde.solver.lbm.solver import LBMSolver

Tensor = torch.Tensor


def _scalar_param(value: torch.Tensor | float) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().reshape(-1)[0].item())
    return float(value)


def reference_ideal_gas_pressure(solver: LBMSolver, *, context: str) -> float:
    """
    Return the far-field pressure ``ρ_ref R T_ref`` of the physics' reference state.

    A RELAX outflow uses it when the condition does not set ``p_inf``. The function
    reads the live parameters. The value is therefore in the solver's units inside a
    bracket, like the observables it is compared with, and it follows a driven
    reference.

    Args:
        solver: The LBM solver.
        context: Name of the reader, which the error names.

    Returns:
        The pressure, a float.

    Raises:
        RuntimeError: If the reference density or temperature is not set.
    """
    parameters = solver.context.physics_parameters_as(
        CompressibleFluidsPhysicsParameters, reader=context
    )
    reference = parameters.reference
    if reference.density is None or reference.temperature is None:
        raise RuntimeError(
            f"{context} requires physics.parameters.reference.density and "
            ".temperature when p_inf is not set on the BC"
        )
    return _scalar_param(
        reference.density * parameters.R_specific * reference.temperature
    )


def reference_length_in_cells(solver: LBMSolver, *, context: str) -> float | None:
    """
    Return the reference length of the physics in cells, or ``None`` if none is stated.

    The parameter conversion leaves ``reference.length`` in the case's units. The
    function reads it there, whichever units the context is in, and divides it by the
    length that one lattice unit measures.

    Args:
        solver: The LBM solver.
        context: Name of the reader, which the error names.

    Returns:
        The length in cells, or ``None``.
    """
    case = solver.context.physics_parameters_as(
        CompressibleFluidsPhysicsParameters, reader=context, case_units=True
    )
    length = case.reference.length
    if length is None:
        return None
    return _scalar_param(length) / solver.context.units.conversion.C_x


def resolve_kinematic_viscosity_lattice(
    solver: LBMSolver,
    observables: Mapping[str, Any],
    *,
    viscous: bool,
    context: str,
) -> float:
    """
    Return the kinematic viscosity ν in lattice units for the viscous CBC ``V``.

    The CBC is that of [@Klass2024]. The viscosity is ``dynamic_viscosity / ⟨ρ⟩`` from the current observables. The
    compressible ``τ = 0.5 + μ/p`` path is pressure-based. The viscous Navier–Stokes
    term uses ``ν = μ/ρ``.

    Args:
        solver: The LBM solver.
        observables: The observables by name. ``density`` must be a tensor when ``viscous``
            is true.
        viscous: Whether the condition is viscous. If false, the viscosity is 0.
        context: Name of the reader, which the error names.

    Returns:
        The viscosity ``μ / ⟨ρ⟩`` with the mean density ``⟨ρ⟩``, or 0 when not viscous.

    Raises:
        RuntimeError: If ``density`` is not a tensor or its mean is not positive.
    """
    if not viscous:
        return 0.0
    parameters = solver.context.physics_parameters_as(
        CompressibleFluidsPhysicsParameters, reader=context
    )
    mu = _scalar_param(parameters.dynamic_viscosity)
    density = observables.get("density")
    if not isinstance(density, Tensor):
        raise RuntimeError(
            f"{context} with dynamic_viscosity requires observables['density']"
        )
    rho = float(density.mean().detach().cpu().item())
    if rho <= 0.0:
        raise RuntimeError(f"{context} requires positive mean density for ν = μ/ρ")
    return mu / rho


def require_integer_lattice(solver: LBMSolver, *, context: str) -> Lattice:
    """
    Return the velocity set of the solver, which must have integer links.

    Args:
        solver: The LBM solver.
        context: Name of the reader, which the error names.

    Returns:
        The velocity set.

    Raises:
        RuntimeError: If the solver has no velocity set.
    """
    lattice = solver.lattice
    if lattice is None:
        raise RuntimeError(f"{context} requires a solver with a velocity set")
    assert lattice.integer_links is not None  # an error for a set without them
    return lattice


@dataclass(frozen=True, slots=True)
class OpenFaceLatticeContext:
    """
    Lattice units, grid scales and ideal-gas constants for open domain faces.

    Args:
        lattice: The velocity set, with integer links.
        dt: Time step, as ``discretization_scales`` returns it.
        dx_t: Cell size, as the tuple that ``discretization_scales`` returns.
        gamma: Specific heat ratio.
        R_specific: Specific gas constant.
        prandtl: Prandtl number.
    """

    lattice: Lattice
    dt: float
    dx_t: tuple[float, ...]
    gamma: float
    R_specific: float
    prandtl: float


def resolve_open_face_lattice_context(
    solver: LBMSolver, *, context: str
) -> OpenFaceLatticeContext:
    """
    Collect the lattice, grid scales and ideal-gas constants that an open face reads.

    Args:
        solver: The LBM solver.
        context: Name of the reader, which the error names.

    Returns:
        The lattice context of the open face.
    """
    from neurde.solver.lbm.boundaries.boundary_ops import (
        discretization_scales,
    )

    lattice = require_integer_lattice(solver, context=context)
    dt, dx_t = discretization_scales(solver)
    parameters = solver.context.physics_parameters_as(
        CompressibleFluidsPhysicsParameters, reader=context
    )
    return OpenFaceLatticeContext(
        lattice=lattice,
        dt=dt,
        dx_t=tuple(dx_t),
        gamma=_scalar_param(parameters.specific_heat_ratio),
        R_specific=_scalar_param(parameters.R_specific),
        prandtl=_scalar_param(parameters.prandtl),
    )
