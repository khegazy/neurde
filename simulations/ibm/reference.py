# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Analytic and paper references of the continuum-IBM cases.

The file holds the closed forms of the Couette flow of [@Lerogeron2025, Case 2, Eqs. 42-44],
and the conduction strip. It holds the
integral targets of [@Lerogeron2025, Case 3, Table 3], which ``drag_coefficient_2d`` and
``shock_standoff_over_d`` measure. ``fields``, ``gates`` and ``score`` give the
reference tensors, the acceptance ceilings and the metrics that ``verify.py`` compares.

``verify.py`` of this group imports the file as ``ref``, and
``tests/simulations/test_ibm_reference.py`` imports the Case 3 measures. It is a
separate file because the formulas need no solver, so the tests and the verifiers read
them without building one.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from neurde.api.evaluation import relative_l2_error
from torch import Tensor

# [@Lerogeron2025, Table 2] (H = 100 Δ) — paper targets / neurde soft ceilings.
PAPER_TABLE2 = {
    "t_passive": {"eps_U": 2.1e-2, "eps_T": 3.4e-3},
    "hybrid": {"eps_U": 2.1e-2, "eps_T": 3.3e-3},
}
NEURDE_SOFT_GATES = {"eps_U": 2.5e-2, "eps_T": 5.0e-3}
SPRINT_GATE = 1e-4

# Conduction-strip unit test (U=0, dual isothermal plates): rest fluid + linear T.
NEURDE_SOFT_GATES_CONDUCTION = {"eps_U": 1.0e-2, "eps_T": 5.0e-3}

# [@Lerogeron2025, Table 3] (Ma∞=2, Re∞=300) — Hybrid IBM-GN "Present".
PAPER_TABLE3 = {"delta_shock_over_D": 0.72, "Cd": 1.60}
# Soft windows: literature Cd ~1.51–1.60, standoff ~0.69–0.73; allow smoke slack.
NEURDE_SOFT_GATES_CYLINDER_MA2 = {
    "Cd_lo": 1.40,
    "Cd_hi": 1.80,
    "delta_shock_lo": 0.55,
    "delta_shock_hi": 0.90,
    "sprint": SPRINT_GATE,
}

CITATION = (
    "Lerogeron et al. (2025), Int. J. Numer. Methods Eng. 126, e7647, "
    "doi:10.1002/nme.7647 (Case 2 thermal Couette, Table 2)"
)
CITATION_CASE3 = (
    "Lerogeron et al. (2025), Int. J. Numer. Methods Eng. 126, e7647, "
    "doi:10.1002/nme.7647 (Case 3 Ma=2 cylinder, Table 3)"
)


def couette_zeta(*, gamma: float, mach: float, prandtl: float = 1.0) -> float:
    """
    Return the parameter ζ = Pr (γ−1) Ma² / 2 of the paper's thermal Couette flow.

    The definition is the one that follows [@Lerogeron2025, Eq. 44].

    Args:
        gamma: The specific heat ratio.
        mach: The Mach number.
        prandtl: The Prandtl number.

    Returns:
        The parameter ζ.
    """
    return float(prandtl) * 0.5 * (float(gamma) - 1.0) * float(mach) ** 2


def analytic_u_star(eta: Tensor | float, zeta: float) -> Tensor:
    """
    Solve [@Lerogeron2025, Eq. 44] for the normalized velocity.

    The velocity is ``u* = u_x / U_B`` at the height ``η = y / H``. The solver is a
    Newton iteration of at most 60 steps on the rearranged form::

        u*(1 + ζ) − (ζ/3) u*³ = (1 + 2ζ/3) η

    Args:
        eta: The normalized height ``η``, a float or a tensor.
        zeta: The parameter ζ of the flow.

    Returns:
        The velocity ``u*`` in float64, shaped like *eta*.
    """
    eta_t = torch.as_tensor(eta, dtype=torch.float64)
    z = float(zeta)
    rhs = (1.0 + (2.0 / 3.0) * z) * eta_t
    u = eta_t.clone()
    for _ in range(60):
        f = u * (1.0 + z) - (z / 3.0) * u.pow(3) - rhs
        fp = (1.0 + z) - z * u.pow(2)
        du = f / fp.clamp_min(1e-30)
        u = u - du
        if float(du.abs().max()) < 1e-14:
            break
    return u.to(dtype=eta_t.dtype)


def analytic_temperature(u_star: Tensor, *, t_wall: float, zeta: float) -> Tensor:
    """
    Return the Couette temperature ``T = T_B (1 + ζ [1 − (u*)²])`` of equation (43).

    Args:
        u_star: The normalized velocity ``u* = u_x / U_B``.
        t_wall: The wall temperature ``T_B``.
        zeta: The parameter ζ of the flow.

    Returns:
        The temperature, shaped like *u_star*.
    """
    return float(t_wall) * (1.0 + float(zeta) * (1.0 - u_star.pow(2)))


def analytic_conduction_temperature(
    eta: Tensor | float, *, t_bottom: float, t_top: float
) -> Tensor:
    """
    Return the steady conduction temperature ``T(η) = T_bot + (T_top − T_bot) η``.

    The fluid is at rest.

    Args:
        eta: The normalized height ``η = y / H``, a float or a tensor.
        t_bottom: The temperature of the bottom wall.
        t_top: The temperature of the top wall.

    Returns:
        The temperature in float64, shaped like *eta*.
    """
    eta_t = torch.as_tensor(eta, dtype=torch.float64)
    return float(t_bottom) + (float(t_top) - float(t_bottom)) * eta_t


def relative_l2(pred: Tensor, ref: Tensor) -> float:
    """
    Return the relative L2 error of [@Lerogeron2025, Table 2] between *pred* and *ref*.

    The error is ``√(Σ(pred−ref)² / Σ ref²)``.

    Args:
        pred: The predicted values.
        ref: The reference values, shaped like *pred*.

    Returns:
        The error. The computation is in float64.
    """
    return float(relative_l2_error(pred.double(), ref.double()))


def effective_wall_from_linear_fit(
    y: Tensor,
    T: Tensor,
    *,
    t_bottom: float,
    t_top: float,
    y_bottom: float,
    y_top: float,
) -> dict[str, float]:
    """
    Fit ``T ≈ a + b y`` on the bulk gap cells and extrapolate to where ``T = T_wall``.

    The bulk cells have ``0.1 < η < 0.9``, with ``η`` measured from *y_bottom* over the
    gap. The function compares the extrapolated walls to the geometric edges of the
    fluid gap, *y_bottom* and *y_top*. A systematic inward shift of the order of the IBM
    δ support signals a diffuse interface and an effective wall. It explains a soft
    ``ε_T``.

    Args:
        y: The y positions of the gap cells, in cell units.
        T: The temperature at those cells, shaped like *y*.
        t_bottom: The temperature of the bottom wall.
        t_top: The temperature of the top wall.
        y_bottom: The y position of the bottom edge of the fluid gap.
        y_top: The y position of the top edge of the fluid gap.

    Returns:
        The fit and the wall shifts, in cell units: ``T_fit_intercept`` ``a``,
        ``T_fit_slope`` ``b``, ``y_eff_bottom``, ``y_eff_top``, ``dy_bottom``
        (``y_eff_bottom - y_bottom``), ``dy_top`` (``y_top - y_eff_top``), ``H_eff``,
        ``H_geom`` and ``dH`` (``H_eff - H_geom``).

    Raises:
        ValueError: If fewer than 4 cells are in the bulk, or the fitted slope is
            degenerate.
    """
    y64 = y.to(dtype=torch.float64).reshape(-1)
    T64 = T.to(dtype=torch.float64).reshape(-1)
    H = max(float(y_top - y_bottom), 1e-12)
    eta = (y64 - float(y_bottom)) / H
    bulk = (eta > 0.1) & (eta < 0.9)
    if int(bulk.sum().item()) < 4:
        raise ValueError("need ≥4 bulk gap cells for effective-wall fit")
    yb = y64[bulk]
    Tb = T64[bulk]
    A = torch.stack([torch.ones_like(yb), yb], dim=1)
    coef, *_ = torch.linalg.lstsq(A, Tb.unsqueeze(1), driver="gels")
    a = float(coef[0, 0].item())
    b = float(coef[1, 0].item())
    if abs(b) < 1e-30:
        raise ValueError("degenerate T(y) slope in effective-wall fit")
    y_eff_bot = (float(t_bottom) - a) / b
    y_eff_top = (float(t_top) - a) / b
    return {
        "T_fit_intercept": a,
        "T_fit_slope": b,
        "y_eff_bottom": y_eff_bot,
        "y_eff_top": y_eff_top,
        "dy_bottom": y_eff_bot - float(y_bottom),
        "dy_top": float(y_top) - y_eff_top,
        "H_eff": y_eff_top - y_eff_bot,
        "H_geom": H,
        "dH": (y_eff_top - y_eff_bot) - H,
    }


def fluid_gap_mask(
    *,
    ny: int,
    y_bottom: float,
    y_top: float,
    device: torch.device,
    dtype: torch.dtype = torch.float64,
) -> tuple[Tensor, Tensor]:
    """
    Return the 1D y mask and ``η`` of the main Couette gap.

    The gap lies between the channel-facing plate faces. The mask excludes solid rows.
    The cell centres are at the indices ``j = 0 … ny - 1``.

    Args:
        ny: The number of cells along y.
        y_bottom: The y position of the bottom face of the gap, in cell units.
        y_top: The y position of the top face of the gap, in cell units.
        device: The device of the result.
        dtype: The floating-point type of ``η``.

    Returns:
        The boolean mask of the cells strictly inside the gap, shape ``(ny,)``, and the
        normalized height ``η = (j - y_bottom) / H`` of every cell, shape ``(ny,)``.
    """
    yy = torch.arange(ny, device=device, dtype=dtype)
    inside = (yy > y_bottom) & (yy < y_top)
    H = max(float(y_top - y_bottom), 1e-12)
    eta = (yy - y_bottom) / H
    return inside, eta


def wrap_gap_mask(
    *,
    ny: int,
    y_bottom_outer: float,
    y_top_outer: float,
    device: torch.device,
    dtype: torch.dtype = torch.float64,
) -> tuple[Tensor, Tensor]:
    """
    Return the 1D y mask and ``η`` of the periodic wrap-around Couette gap.

    The outer faces sit halfway outside the inclusive solid boxes, as in
    ``init_thermal_couette``. The value ``η = 0`` is at the stationary bottom outer
    face. The value ``η = 1`` is at the moving top outer face. The arc runs along +y
    with the wrap from the top outer face, and ``η = 1 − arc / H``.

    Args:
        ny: The number of cells along y.
        y_bottom_outer: The y position of the bottom outer face, in cell units.
        y_top_outer: The y position of the top outer face, in cell units.
        device: The device of the result.
        dtype: The floating-point type of ``η``.

    Returns:
        The boolean mask of the cells strictly inside the wrap gap, shape ``(ny,)``, and
        ``η`` of every cell, shape ``(ny,)``.
    """
    yy = torch.arange(ny, device=device, dtype=dtype)
    inside = (yy > y_top_outer) | (yy < y_bottom_outer)
    H = max((float(ny) - float(y_top_outer)) + float(y_bottom_outer), 1e-12)
    arc = torch.where(
        yy >= y_top_outer,
        yy - y_top_outer,
        yy + (float(ny) - y_top_outer),
    )
    eta = 1.0 - arc / H
    return inside, eta


def couette_params(cfg: Mapping[str, Any]) -> dict[str, float]:
    """
    Return the Couette wall and closure scalars of the solver's parameters.

    The wall temperature is the first that exists of ``initial_conditions.temperature``,
    ``reference.temperature`` and ``temperature``. It is 0.2 if none exists. The
    specific heat ratio defaults to 1.4 and the Prandtl number to 1.

    Args:
        cfg: The physics parameters of the solver as a mapping. It needs ``mach`` and
            ``velocity_init``.

    Returns:
        ``u_wall`` (``velocity_init``), ``t_wall`` and ``zeta``.
    """
    ic = cfg.get("initial_conditions") or {}
    if not isinstance(ic, Mapping):
        ic = {}
    ref = cfg.get("reference") or {}
    if not isinstance(ref, Mapping):
        ref = {}
    gamma = float(cfg.get("specific_heat_ratio", 1.4))
    mach = float(cfg["mach"])
    pr = float(cfg.get("prandtl", 1.0))
    t_wall = (
        ic.get("temperature") or ref.get("temperature") or cfg.get("temperature", 0.2)
    )
    return {
        "u_wall": float(cfg["velocity_init"]),
        "t_wall": float(t_wall),
        "zeta": couette_zeta(gamma=gamma, mach=mach, prandtl=pr),
    }


def fields(
    cfg: Mapping[str, Any],
    grid: Sequence[int],
    *,
    y_bottom: float,
    y_top: float,
    dim: int,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, Tensor]:
    """
    Return the analytic Couette velocity and temperature on the Eulerian grid.

    The shapes match the LBM observables. Outside the main gap the fields are zero, so
    callers mask with ``fluid_gap_mask`` or ``score``.

    Args:
        cfg: The physics parameters of the solver as a mapping. ``couette_params`` reads
            it.
        grid: The number of cells along each axis, at least ``(nx, ny)``.
        y_bottom: The y position of the bottom face of the gap, in cell units.
        y_top: The y position of the top face of the gap, in cell units.
        dim: Ignored. The Couette reference is always a 2D channel. The argument keeps
            the API of the other references.
        device: The device of the result. ``None`` means CPU.
        dtype: The floating-point type of the result. ``None`` means float64.

    Returns:
        ``velocity``, shape ``(1, 2, nx, ny)``, and ``temperature``, shape
        ``(1, 1, nx, ny)``.

    Raises:
        ValueError: If *grid* has fewer than 2 axes.
    """
    del dim  # Couette reference is always 2D channel; dim kept for API parity
    if len(grid) < 2:
        raise ValueError(f"Couette fields need a 2D grid, got {list(grid)}")
    nx, ny = int(grid[0]), int(grid[1])
    device = torch.device("cpu") if device is None else torch.device(device)
    dtype = torch.float64 if dtype is None else dtype
    p = couette_params(cfg)
    inside, eta = fluid_gap_mask(
        ny=ny,
        y_bottom=y_bottom,
        y_top=y_top,
        device=device,
        dtype=torch.float64,
    )
    u_star = analytic_u_star(eta, float(p["zeta"])).to(device=device, dtype=dtype)
    t_row = analytic_temperature(
        u_star, t_wall=float(p["t_wall"]), zeta=float(p["zeta"])
    ).to(device=device, dtype=dtype)
    ux = torch.zeros(ny, device=device, dtype=dtype)
    temp = torch.zeros(ny, device=device, dtype=dtype)
    ux[inside] = float(p["u_wall"]) * u_star[inside]
    temp[inside] = t_row[inside]
    velocity = torch.zeros(1, 2, nx, ny, device=device, dtype=dtype)
    temperature = torch.zeros(1, 1, nx, ny, device=device, dtype=dtype)
    velocity[0, 0] = ux.unsqueeze(0).expand(nx, ny)
    temperature[0, 0] = temp.unsqueeze(0).expand(nx, ny)
    return {"velocity": velocity, "temperature": temperature}


def fields_conduction(
    grid: Sequence[int],
    *,
    y_bottom: float,
    y_top: float,
    t_bottom: float,
    t_top: float,
    dim: int,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, Tensor]:
    """
    Return the conduction reference: ``u = 0`` and a linear ``T(η)`` in the main gap.

    Outside the gap the fields are zero, so callers score with ``fluid_gap_mask``.

    Args:
        grid: The number of cells along each axis, at least ``(nx, ny)``.
        y_bottom: The y position of the bottom face of the gap, in cell units.
        y_top: The y position of the top face of the gap, in cell units.
        t_bottom: The temperature of the bottom wall.
        t_top: The temperature of the top wall.
        dim: Ignored. The reference is always 2D.
        device: The device of the result. ``None`` means CPU.
        dtype: The floating-point type of the result. ``None`` means float64.

    Returns:
        ``velocity``, shape ``(1, 2, nx, ny)``, and ``temperature``, shape
        ``(1, 1, nx, ny)``.

    Raises:
        ValueError: If *grid* has fewer than 2 axes.
    """
    del dim
    if len(grid) < 2:
        raise ValueError(f"conduction fields need a 2D grid, got {list(grid)}")
    nx, ny = int(grid[0]), int(grid[1])
    device = torch.device("cpu") if device is None else torch.device(device)
    dtype = torch.float64 if dtype is None else dtype
    inside, eta = fluid_gap_mask(
        ny=ny,
        y_bottom=y_bottom,
        y_top=y_top,
        device=device,
        dtype=torch.float64,
    )
    t_row = analytic_conduction_temperature(eta, t_bottom=t_bottom, t_top=t_top).to(
        device=device, dtype=dtype
    )
    temp = torch.zeros(ny, device=device, dtype=dtype)
    temp[inside] = t_row[inside]
    velocity = torch.zeros(1, 2, nx, ny, device=device, dtype=dtype)
    temperature = torch.zeros(1, 1, nx, ny, device=device, dtype=dtype)
    temperature[0, 0] = temp.unsqueeze(0).expand(nx, ny)
    return {"velocity": velocity, "temperature": temperature}


def gates(cfg: Mapping[str, Any] | None = None) -> dict[str, float]:
    """
    Return the Neurde soft acceptance ceilings of the Couette case.

    The keys are ``eps_U``, ``eps_T`` and ``sprint``. A key of the overrides replaces
    its ceiling. The lowercase keys ``eps_u`` and ``eps_t`` are aliases.

    Args:
        cfg: The overrides. A mapping with a ``gates`` mapping uses that inner mapping.
            Any other mapping is read directly. ``None`` keeps the defaults.

    Returns:
        The ceiling of each key.
    """
    out = {
        "eps_U": float(NEURDE_SOFT_GATES["eps_U"]),
        "eps_T": float(NEURDE_SOFT_GATES["eps_T"]),
        "sprint": float(SPRINT_GATE),
    }
    if cfg:
        override = cfg.get("gates") if isinstance(cfg.get("gates"), Mapping) else cfg
        if isinstance(override, Mapping):
            for key in ("eps_U", "eps_T", "sprint", "eps_u", "eps_t"):
                if key in override:
                    canon = {"eps_u": "eps_U", "eps_t": "eps_T"}.get(key, key)
                    out[canon] = float(override[key])
    return out


def gates_conduction(cfg: Mapping[str, Any] | None = None) -> dict[str, float]:
    """
    Return the soft ceilings of the conduction strip unit test.

    The keys are ``eps_U``, ``eps_T`` and ``sprint``. A key of the overrides replaces
    its ceiling. The lowercase keys ``eps_u`` and ``eps_t`` are aliases.

    Args:
        cfg: The overrides. A mapping with a ``gates`` mapping uses that inner mapping.
            Any other mapping is read directly. ``None`` keeps the defaults.

    Returns:
        The ceiling of each key.
    """
    out = {
        "eps_U": float(NEURDE_SOFT_GATES_CONDUCTION["eps_U"]),
        "eps_T": float(NEURDE_SOFT_GATES_CONDUCTION["eps_T"]),
        "sprint": float(SPRINT_GATE),
    }
    if cfg:
        override = cfg.get("gates") if isinstance(cfg.get("gates"), Mapping) else cfg
        if isinstance(override, Mapping):
            for key in ("eps_U", "eps_T", "sprint", "eps_u", "eps_t"):
                if key in override:
                    canon = {"eps_u": "eps_U", "eps_t": "eps_T"}.get(key, key)
                    out[canon] = float(override[key])
    return out


def gates_cylinder_ma2(cfg: Mapping[str, Any] | None = None) -> dict[str, float]:
    """
    Return the soft windows of Case 3 for ``Cd`` and the shock standoff.

    The keys are ``Cd_lo``, ``Cd_hi``, ``delta_shock_lo``, ``delta_shock_hi`` and
    ``sprint``. A key of the overrides replaces its value.

    Args:
        cfg: The overrides. A mapping with a ``gates`` mapping uses that inner mapping.
            Any other mapping is read directly. ``None`` keeps the defaults.

    Returns:
        The value of each key.
    """
    out = {k: float(v) for k, v in NEURDE_SOFT_GATES_CYLINDER_MA2.items()}
    if cfg:
        override = cfg.get("gates") if isinstance(cfg.get("gates"), Mapping) else cfg
        if isinstance(override, Mapping):
            for key in out:
                if key in override:
                    out[key] = float(override[key])
    return out


def drag_coefficient_2d(
    density: Tensor,
    velocity: Tensor,
    pressure: Tensor,
    *,
    center: tuple[float, float],
    radius: float,
    rho_inf: float,
    u_inf: float,
) -> float:
    """
    Return the 2D drag coefficient from a momentum balance on a box.

    The box surrounds the obstacle. In steady flow the force on the obstacle is the net
    outward flux of streamwise momentum through the box. The force is
    ``F_d = -∮ (ρ u (u·n) + p n_x) dS``, and ``Cd = 2 F_d / (ρ∞ U∞² D)``. The viscous
    stress at the faces is negligible there. The box runs ``1 D`` upstream of the
    obstacle, ``1.5 D`` downstream of it and ``3 D`` to each side. The grid clips the
    box. The function reads the flow only, so it does not depend on how the solver
    enforces the obstacle. The sum of an immersed-boundary force would also count the
    force on the interior fluid, which is not the force on the obstacle.

    Args:
        density: The density, shape ``(1, 1, nx, ny)``.
        velocity: The velocity, shape ``(1, 2, nx, ny)``.
        pressure: The pressure, shape ``(1, 1, nx, ny)``.
        center: The ``(x, y)`` position of the obstacle centre, in cell units.
        radius: The radius of the obstacle, in cells. The diameter is ``D = 2 radius``.
        rho_inf: The freestream density ``ρ∞``.
        u_inf: The freestream speed ``U∞``.

    Returns:
        The drag coefficient ``Cd``.
    """
    diameter = 2.0 * radius
    nx, ny = int(density.shape[-2]), int(density.shape[-1])
    x0 = max(1, int(center[0] - radius - diameter))
    x1 = min(nx - 2, int(center[0] + radius + 1.5 * diameter))
    y0 = max(1, int(center[1] - 3.0 * diameter))
    y1 = min(ny - 2, int(center[1] + 3.0 * diameter))
    rho = density[0, 0].to(dtype=torch.float64)
    ux = velocity[0, 0].to(dtype=torch.float64)
    uy = velocity[0, 1].to(dtype=torch.float64)
    p = pressure[0, 0].to(dtype=torch.float64)
    flux_x = rho * ux * ux + p
    flux_y = rho * ux * uy
    outward = (
        flux_x[x1, y0 : y1 + 1].sum()
        - flux_x[x0, y0 : y1 + 1].sum()
        + flux_y[x0 : x1 + 1, y1].sum()
        - flux_y[x0 : x1 + 1, y0].sum()
    )
    q = 0.5 * rho_inf * u_inf**2 * diameter
    return float(-outward) / q


def shock_standoff_over_d(
    density: Tensor,
    *,
    center_x: float,
    center_y: float,
    radius: float,
    rho_inf: float,
    mach: float,
    gamma: float,
) -> float:
    """
    Return the bow shock standoff ``Δshock / D`` along the upstream centerline.

    The shock sits where the density first reaches half of the normal-shock rise. The
    function reads the density from the inflow side, with a linear interpolation between
    cells. The rise is ``ρ∞ (γ+1) M² / ((γ-1) M² + 2) - ρ∞``. The standoff is the
    distance from that position to the wall point ``center_x - radius``, divided by
    ``D``. The position of the steepest gradient is not used. The subsonic layer in
    front of the obstacle carries standing density stripes, also with a sharp wall. At
    higher resolution their gradient is as steep as the shock's.

    Args:
        density: The density, with shape ``(1, 1, nx, ny)``, ``(1, nx, ny)`` or
            ``(nx, ny)``.
        center_x: The x position of the obstacle centre, in cell units.
        center_y: The y position of the obstacle centre, in cell units.
        radius: The radius of the obstacle, in cells. The diameter is ``D = 2 radius``.
        rho_inf: The freestream density ``ρ∞``.
        mach: The freestream Mach number.
        gamma: The specific heat ratio.

    Returns:
        The standoff in diameters, or NaN if no cell reaches the level.
    """
    if density.ndim == 4:
        rho = density[0, 0]
    elif density.ndim == 3:
        rho = density[0]
    else:
        rho = density
    nx, ny = int(rho.shape[0]), int(rho.shape[1])
    j = max(0, min(ny - 1, int(round(float(center_y)))))
    x_wall = float(center_x) - float(radius)
    row = rho[: max(2, min(nx, int(math.floor(x_wall)))), j].to(dtype=torch.float64)
    m2 = float(mach) ** 2
    rho_normal = rho_inf * (gamma + 1.0) * m2 / ((gamma - 1.0) * m2 + 2.0)
    level = rho_inf + 0.5 * (rho_normal - rho_inf)
    above = torch.nonzero(row[2:] >= level)
    if above.numel() == 0:
        return float("nan")
    k = int(above[0].item()) + 2
    lo, hi = float(row[k - 1]), float(row[k])
    x_shock = (k - 1) + (level - lo) / (hi - lo)
    return (x_wall - x_shock) / (2.0 * float(radius))


def score(
    predicted: Mapping[str, Tensor],
    reference: Mapping[str, Tensor],
    *,
    mask: Tensor | None = None,
    y_bottom: float | None = None,
    y_top: float | None = None,
) -> dict[str, float]:
    """
    Return the relative L2 errors of the x-averaged main-gap profiles.

    The norm is the one of [@Lerogeron2025, Table 2]. Both mappings need ``velocity`` and ``temperature``,
    shaped ``(1, c, nx, ny)`` or ``(c, nx, ny)``. If *mask* is ``None``, the function
    builds the gap mask from *y_bottom* and *y_top*, and they are then required.

    Args:
        predicted: The predicted fields.
        reference: The reference fields, as ``fields`` returns them.
        mask: The boolean mask of the gap cells along y, shape ``(ny,)``.
        y_bottom: The y position of the bottom face of the gap, in cell units.
        y_top: The y position of the top face of the gap, in cell units.

    Returns:
        ``eps_U`` and ``eps_T``, the errors of the velocity along x and of the
        temperature, and ``n_gap_cells``, the number of gap cells.

    Raises:
        ValueError: If *mask* is ``None`` and *y_bottom* or *y_top* is ``None``.
    """
    vel_p = predicted["velocity"]
    temp_p = predicted["temperature"]
    vel_r = reference["velocity"]
    temp_r = reference["temperature"]
    if vel_p.ndim == 4:
        ux_p, T_p = vel_p[0, 0], temp_p[0, 0]
        ux_r, T_r = vel_r[0, 0], temp_r[0, 0]
    else:
        ux_p, T_p = vel_p[0], temp_p[0]
        ux_r, T_r = vel_r[0], temp_r[0]
    ny = int(ux_p.shape[-1])
    if mask is None:
        if y_bottom is None or y_top is None:
            raise ValueError("score requires mask=... or y_bottom= and y_top=")
        mask, _eta = fluid_gap_mask(
            ny=ny,
            y_bottom=float(y_bottom),
            y_top=float(y_top),
            device=ux_p.device,
            dtype=torch.float64,
        )
    ux_p_prof = ux_p.to(dtype=torch.float64).mean(dim=0)[mask]
    T_p_prof = T_p.to(dtype=torch.float64).mean(dim=0)[mask]
    ux_r_prof = ux_r.to(dtype=torch.float64).mean(dim=0)[mask]
    T_r_prof = T_r.to(dtype=torch.float64).mean(dim=0)[mask]
    return {
        "eps_U": relative_l2(ux_p_prof, ux_r_prof),
        "eps_T": relative_l2(T_p_prof, T_r_prof),
        "n_gap_cells": int(mask.sum().item()),
    }


def score_conduction(
    predicted: Mapping[str, Tensor],
    reference: Mapping[str, Tensor],
    *,
    y_bottom: float,
    y_top: float,
    u_scale: float,
) -> dict[str, float]:
    """
    Return the conduction strip errors of the temperature and of the velocity.

    The temperature error is a relative L2 error. The reference fluid is at rest, so
    ``u ≡ 0``. A relative ``ε_U`` of the Couette type then blows up on roundoff. The
    function uses ``√(mean u²) / u_scale`` instead, over the gap cells, where
    ``u_scale`` is about the sound speed.

    Args:
        predicted: The predicted fields ``velocity`` and ``temperature``.
        reference: The reference fields. Only ``temperature`` is read.
        y_bottom: The y position of the bottom face of the gap, in cell units.
        y_top: The y position of the top face of the gap, in cell units.
        u_scale: The velocity scale, in the units of the velocity.

    Returns:
        ``eps_U`` (``u_rms / u_scale``), ``eps_T``, ``u_rms`` and ``n_gap_cells``.
    """
    vel_p = predicted["velocity"]
    temp_p = predicted["temperature"]
    temp_r = reference["temperature"]
    if vel_p.ndim == 4:
        ux_p, uy_p = vel_p[0, 0], vel_p[0, 1]
        T_p = temp_p[0, 0]
        T_r = temp_r[0, 0]
    else:
        ux_p, uy_p = vel_p[0], vel_p[1] if vel_p.shape[0] > 1 else vel_p[0]
        T_p = temp_p[0]
        T_r = temp_r[0]
    ny = int(ux_p.shape[-1])
    mask, _eta = fluid_gap_mask(
        ny=ny,
        y_bottom=float(y_bottom),
        y_top=float(y_top),
        device=ux_p.device,
        dtype=torch.float64,
    )
    ux = ux_p.to(dtype=torch.float64).mean(dim=0)[mask]
    uy = uy_p.to(dtype=torch.float64).mean(dim=0)[mask]
    T_p_prof = T_p.to(dtype=torch.float64).mean(dim=0)[mask]
    T_r_prof = T_r.to(dtype=torch.float64).mean(dim=0)[mask]
    speed2 = ux.pow(2) + uy.pow(2)
    u_rms = math.sqrt(float(speed2.mean().clamp_min(0.0)))
    scale = max(float(u_scale), 1e-30)
    return {
        "eps_U": u_rms / scale,
        "eps_T": relative_l2(T_p_prof, T_r_prof),
        "u_rms": u_rms,
        "n_gap_cells": int(mask.sum().item()),
    }


def score_couette_fields(
    velocity: Tensor,
    temperature: Tensor,
    *,
    u_wall: float,
    t_wall: float,
    y_bottom: float,
    y_top: float,
    zeta: float,
) -> dict[str, Any]:
    """
    Return the L2 errors of the main-gap profiles against the analytic ones.

    The profiles are averaged over x.

    Args:
        velocity: The velocity, shaped ``(1, c, nx, ny)`` or ``(c, nx, ny)``.
        temperature: The temperature, shaped like *velocity* with one component.
        u_wall: The wall velocity ``U_B``.
        t_wall: The wall temperature ``T_B``.
        y_bottom: The y position of the bottom face of the gap, in cell units.
        y_top: The y position of the top face of the gap, in cell units.
        zeta: The parameter ζ of the flow.

    Returns:
        ``eps_U``, ``eps_T``, ``n_gap_cells`` and an echo of ``zeta``, ``u_wall``,
        ``t_wall``, ``y_bottom`` and ``y_top``.
    """
    if velocity.ndim == 4:
        ux = velocity[0, 0]
        temp = temperature[0, 0]
    else:
        ux = velocity[0]
        temp = temperature[0]
    ny = int(ux.shape[1])
    inside, eta = fluid_gap_mask(
        ny=ny,
        y_bottom=y_bottom,
        y_top=y_top,
        device=ux.device,
        dtype=torch.float64,
    )
    ux_profile = ux.to(dtype=torch.float64).mean(dim=0)
    T_profile = temp.to(dtype=torch.float64).mean(dim=0)
    eta_f = eta[inside]
    u_star = analytic_u_star(eta_f, zeta)
    u_ref = float(u_wall) * u_star
    T_ref = analytic_temperature(u_star, t_wall=t_wall, zeta=zeta)
    return {
        "eps_U": relative_l2(ux_profile[inside], u_ref),
        "eps_T": relative_l2(T_profile[inside], T_ref),
        "n_gap_cells": int(inside.sum().item()),
        "zeta": float(zeta),
        "u_wall": float(u_wall),
        "t_wall": float(t_wall),
        "y_bottom": float(y_bottom),
        "y_top": float(y_top),
    }
