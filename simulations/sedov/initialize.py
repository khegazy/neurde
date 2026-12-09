# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Paint the initial state of the planar Sedov blast cases.

Two cases register an initializer. ``default`` is the historical capability baseline:
uniform density 1 and a cell-averaged pressure spike at the centre, half of the peak
printed in [@Kallikounis2022, Eq. 60]. ``kallikounis_2022`` follows
[@Kallikounis2022, Fig. 8]: density 1 and a steep Gaussian pressure deposit. The excess
pressure integral ∫(p−p_a)dx of that deposit equals the one of the center cell of
[@Kallikounis2022, Eq. 60]. The Gaussian
width σ = 2 δx is a Neurde label, because the paper says only "steep". The density has no
bump.

The ambient density ρ=10^{-3} printed in [@Kallikounis2022, Eq. 60] conflicts with
[@Kallikounis2022, Fig. 8], where ρ∞≈1 and
the peak is about 6. The private helpers ``_sedov_eq60_piecewise`` and
``_sedov_eq60_printed_ambient_gaussian`` keep the printed-ambient probes of the Grad
docs. This file does not import ``reference.py``, so painting a case needs no ExactPack.
"""

import math

import torch
from neurde.api.core import Fields
from neurde.api.initialization import InitializeContext, initializer, paint_observables
from neurde.api.solvers import KineticSolver

# Numbers printed in [@Kallikounis2022, Eq. 60] (energy bookkeeping + Grad stress probes).
_EQ60_P_CENTER = 2.56e8
_EQ60_P_AMB = 4e-13
_EQ60_RHO_CENTER = 1.0
_EQ60_RHO_AMB_PRINTED = 1e-3


def _sedov_cell_average_centered_pressure_spike(
    x: torch.Tensor,
    center: float,
    ambient_pressure: float,
    printed_spike_pressure: float,
) -> torch.Tensor:
    """
    Return the ambient pressure with a one-cell spike of half the printed pressure.

    The spike fills the cell around *center*. This is the historical default state.

    Args:
        x: The cell centres, a 1-D tensor in the case's length units.
        center: The position of the spike, in the case's length units.
        ambient_pressure: The pressure outside the spike.
        printed_spike_pressure: The printed center pressure. The spike has half of it.

    Returns:
        The pressure at each cell centre, shaped like *x*.
    """
    d, dt = x.device, x.dtype
    p = torch.full_like(x, ambient_pressure)
    dx = x[1] - x[0] if len(x) > 1 else torch.tensor(0.01, device=d, dtype=dt)
    mask = (x >= center - 0.5 * dx) & (x <= center + 0.5 * dx)
    p = torch.where(
        mask,
        torch.tensor(0.5 * printed_spike_pressure, device=d, dtype=dt),
        p,
    )
    return p


def _sedov_eq60_piecewise(
    x: torch.Tensor,
    *,
    center: float = 2.0,
    ambient_density: float = _EQ60_RHO_AMB_PRINTED,
    ambient_pressure: float = _EQ60_P_AMB,
    center_density: float = _EQ60_RHO_CENTER,
    center_pressure: float = _EQ60_P_CENTER,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Return the piecewise state of [@Kallikounis2022, Eq. 60], for docs and probes only.

    The state is Grad-illegal at t = 0. The center cell takes the center values and
    every other cell takes the ambient values. The velocity is zero.

    Args:
        x: The cell centres, a 1-D tensor in the case's length units.
        center: The position of the center cell, in the case's length units.
        ambient_density: The density outside the center cell.
        ambient_pressure: The pressure outside the center cell.
        center_density: The density in the center cell.
        center_pressure: The pressure in the center cell.

    Returns:
        The density, the velocity and the pressure, each shaped like *x*.
    """
    d, dt = x.device, x.dtype
    dx = x[1] - x[0] if len(x) > 1 else torch.tensor(0.01, device=d, dtype=dt)
    mask = (x >= center - 0.5 * dx) & (x <= center + 0.5 * dx)
    rho = torch.where(
        mask,
        torch.tensor(center_density, device=d, dtype=dt),
        torch.tensor(ambient_density, device=d, dtype=dt),
    )
    u = torch.zeros_like(x)
    p = torch.where(
        mask,
        torch.tensor(center_pressure, device=d, dtype=dt),
        torch.tensor(ambient_pressure, device=d, dtype=dt),
    )
    return rho, u, p


def _gaussian_pressure_deposit(
    x: torch.Tensor,
    *,
    center: float,
    ambient_density: float,
    ambient_pressure: float,
    center_pressure: float,
    sigma_dx: float,
    density_center: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Return the ambient state plus Gaussian pressure and optional density deposits.

    The Gaussian has the standard deviation ``sigma_dx * dx``, where ``dx`` is the
    spacing of *x*. A single-point *x* uses ``dx = 0.0025``. The excess pressure
    integrates to (p_c − p_a) ``dx``, with p_c the *center_pressure* and p_a the
    *ambient_pressure*. A density excess of the same form applies when *density_center*
    differs from *ambient_density*. The velocity is zero.

    Args:
        x: The cell centres, a 1-D tensor in the case's length units.
        center: The position of the Gaussian peak, in the case's length units.
        ambient_density: The density far from the peak.
        ambient_pressure: The pressure far from the peak.
        center_pressure: The pressure of the center cell whose excess the Gaussian
            carries.
        sigma_dx: The Gaussian standard deviation σ, in cells.
        density_center: The density of the center cell whose excess the Gaussian
            carries. ``None`` leaves the density uniform.

    Returns:
        The density, the velocity and the pressure, each shaped like *x*.
    """
    d, dt = x.device, x.dtype
    dx = float((x[1] - x[0]).item()) if len(x) > 1 else 0.0025
    sigma = sigma_dx * dx
    g = torch.exp(-0.5 * ((x - center) / sigma) ** 2)
    integ = sigma * math.sqrt(2.0 * math.pi)
    A_p = (center_pressure - ambient_pressure) * dx / integ
    p = torch.full_like(x, ambient_pressure) + torch.tensor(A_p, device=d, dtype=dt) * g
    if density_center is None or density_center == ambient_density:
        rho = torch.full_like(x, ambient_density)
    else:
        A_rho = (density_center - ambient_density) * dx / integ
        rho = (
            torch.full_like(x, ambient_density)
            + torch.tensor(A_rho, device=d, dtype=dt) * g
        )
    u = torch.zeros_like(x)
    return rho, u, p


def _sedov_eq60_printed_ambient_gaussian(
    x: torch.Tensor,
    *,
    center: float = 2.0,
    sigma_dx: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Return the Grad probe with the printed ambient density and a joint Gaussian.

    The ambient density is the printed 1e-3. One Gaussian carries the density excess and
    the pressure excess of the center cell printed in [@Kallikounis2022, Eq. 60]. This is
    the historical probe of the Grad docs.

    Args:
        x: The cell centres, a 1-D tensor in the case's length units.
        center: The position of the Gaussian peak, in the case's length units.
        sigma_dx: The Gaussian standard deviation σ, in cells.

    Returns:
        The density, the velocity and the pressure, each shaped like *x*.
    """
    return _gaussian_pressure_deposit(
        x,
        center=center,
        ambient_density=_EQ60_RHO_AMB_PRINTED,
        ambient_pressure=_EQ60_P_AMB,
        center_pressure=_EQ60_P_CENTER,
        sigma_dx=sigma_dx,
        density_center=_EQ60_RHO_CENTER,
    )


def _sedov_fig8_gaussian(
    x: torch.Tensor,
    *,
    center: float = 2.0,
    sigma_dx: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Return the state of [@Kallikounis2022, Fig. 8]: density 1 and a pressure Gaussian.

    The Gaussian matches [@Kallikounis2022, Eq. 60]. Its pressure excess integrates to the
    excess of one center cell, so the energy matches. The density is uniform at 1.

    Args:
        x: The cell centres, a 1-D tensor in the case's length units.
        center: The position of the Gaussian peak, in the case's length units.
        sigma_dx: The Gaussian standard deviation σ, in cells.

    Returns:
        The density, the velocity and the pressure, each shaped like *x*.
    """
    return _gaussian_pressure_deposit(
        x,
        center=center,
        ambient_density=1.0,
        ambient_pressure=_EQ60_P_AMB,
        center_pressure=_EQ60_P_CENTER,
        sigma_dx=sigma_dx,
        density_center=None,
    )


@initializer("default")
def init_default(solver: KineticSolver, ctx: InitializeContext) -> Fields:
    """
    Paint uniform density with a cell-averaged pressure spike at the centre.

    The spike is half of the peak pressure printed in [@Kallikounis2022, Eq. 60] and fills
    the cell at x = 2.
    The velocity is zero. This is the historical ``sedov/default`` state.

    Args:
        solver: The solver of the run.
        ctx: The initialize context of the case.

    Returns:
        The painted observables: density, velocity and pressure.
    """

    def observables(x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "density": torch.ones_like(x),
            "velocity": torch.zeros_like(x),
            "pressure": _sedov_cell_average_centered_pressure_spike(
                x,
                center=2.0,
                ambient_pressure=_EQ60_P_AMB,
                printed_spike_pressure=_EQ60_P_CENTER,
            ),
        }

    return paint_observables(solver, ctx, observables)


@initializer("kallikounis_2022")
def init_kallikounis_2022(solver: KineticSolver, ctx: InitializeContext) -> Fields:
    """
    Paint a steep Gaussian pressure deposit in uniform density, as in figure 8.

    The Gaussian is centred at x = 2 with a standard deviation of 2 cells. The density
    is 1 and the velocity is zero.

    Args:
        solver: The solver of the run.
        ctx: The initialize context of the case.

    Returns:
        The painted observables: density, velocity and pressure.
    """

    def observables(x: torch.Tensor) -> dict[str, torch.Tensor]:
        rho, u, p = _sedov_fig8_gaussian(x)
        return {"density": rho, "velocity": u, "pressure": p}

    return paint_observables(solver, ctx, observables)
