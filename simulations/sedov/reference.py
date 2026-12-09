# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Evaluate the analytic Sedov-Taylor blast solution through ExactPack.

``sample`` returns the density, velocity, pressure and temperature of the planar
solution for the ``default`` and ``kallikounis_2022`` cases. ``shock_radius`` returns
the shock position. ``energy_from_eq60_cell`` gives the blast energy that figure 8 of
[@Kallikounis2022] and the shipped ``kallikounis_2022`` state share. Run
the file as a script to plot the solution beside figure 8.

The viz code imports ``sample`` from ``simulations/<group>/reference.py`` to overlay the
solution on a rollout. It is a separate file because it needs the ExactPack fork, which
is not on PyPI, and ``initialize.py`` must work without it.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
from neurde.api.core import tensor_to_numpy
from torch import Tensor

try:
    from exactpack.solvers.sedov import CylindricalSedov, PlanarSedov, SphericalSedov
except ImportError as error:
    raise ImportError(
        "The Sedov reference needs the ExactPack fork, which is not on PyPI: "
        "pip install 'exactpack @ git+https://github.com/alexk101/ExactPack@cf6d826'"
    ) from error

Geometry = Literal["planar", "cylindrical", "spherical"]

_EQ60_P_CENTER = 2.56e8
_EQ60_P_AMB = 4e-13

_GEOM_CLS = {
    "planar": "PlanarSedov",
    "cylindrical": "CylindricalSedov",
    "spherical": "SphericalSedov",
}


def energy_from_eq60_cell(
    dx: float,
    *,
    gamma: float = 1.4,
    p_center: float = _EQ60_P_CENTER,
    p_amb: float = _EQ60_P_AMB,
) -> float:
    """
    Return the excess internal energy of one center cell of [@Kallikounis2022, Eq. 60].

    The energy is planar, per unit area. The center cell holds the whole blast, so this
    is the energy of the blast.

    Args:
        dx: The cell width, in the case's length units.
        gamma: The specific heat ratio.
        p_center: The pressure of the center cell.
        p_amb: The ambient pressure.

    Returns:
        The energy ``(p_center - p_amb) / (gamma - 1) * dx``.
    """
    return (p_center - p_amb) / (gamma - 1.0) * float(dx)


def _make_sedov(
    *,
    geometry: Geometry,
    gamma: float,
    rho0: float,
    eblast: float,
    omega: float = 0.0,
) -> PlanarSedov | CylindricalSedov | SphericalSedov:
    """Return the ExactPack solver of *geometry* for a blast of energy *eblast*."""
    from exactpack.solvers import sedov as sedov_mod

    cls = getattr(sedov_mod, _GEOM_CLS[geometry])
    solver = cls(gamma=float(gamma))
    solver.rho0 = float(rho0)
    # *eblast* is the energy of the whole blast. ExactPack's planar solution is the
    # half-line r >= 0 and its ``eblast`` the energy of that half: mirrored about the
    # centre it holds twice ``eblast`` (summed on a symmetric grid, 3.2e6 for 1.6e6), so
    # a planar blast hands it half. The other geometries are the whole sphere or disc.
    solver.eblast = float(eblast) / 2.0 if geometry == "planar" else float(eblast)
    solver.omega = float(omega)
    solver.geometry = {"planar": 1, "cylindrical": 2, "spherical": 3}[geometry]
    return solver


def shock_radius(
    *,
    t: float,
    eblast: float,
    rho0: float = 1.0,
    gamma: float = 1.4,
    geometry: Geometry = "planar",
) -> float:
    """
    Return the shock radius at time *t* from the ExactPack post-shock state.

    Args:
        t: The time since the deposit. A value of 0 or less gives a radius of 0.
        eblast: The energy of the whole blast.
        rho0: The ambient density.
        gamma: The specific heat ratio.
        geometry: The geometry of the blast: ``planar``, ``cylindrical`` or
            ``spherical``.

    Returns:
        The shock radius.
    """
    if t <= 0.0:
        return 0.0
    solver = _make_sedov(geometry=geometry, gamma=gamma, rho0=rho0, eblast=eblast)
    r_probe = np.array([0.0, 1.0e3], dtype=np.float64)
    solver(r_probe, t=float(t))
    return float(solver.r2)


def _sample_sedov_fields(
    x: Tensor,
    *,
    t: float,
    eblast: float,
    rho0: float = 1.0,
    gamma: float = 1.4,
    center: float = 2.0,
    geometry: Geometry = "planar",
    p_amb: float = _EQ60_P_AMB,
) -> dict[str, Tensor]:
    """Evaluate the ExactPack solution at *x*, ambient outside the shock."""
    x_np = np.asarray(tensor_to_numpy(x), dtype=np.float64)
    r = np.abs(x_np - float(center))
    solver = _make_sedov(geometry=geometry, gamma=gamma, rho0=rho0, eblast=eblast)
    sol = solver(r, t=float(t))
    density = np.asarray(sol["density"], dtype=np.float64)
    speed = np.asarray(sol["velocity"], dtype=np.float64)
    pressure = np.asarray(sol["pressure"], dtype=np.float64)
    r2 = float(solver.r2)

    outside = r > r2
    density = np.where(outside, rho0, density)
    speed = np.where(outside, 0.0, speed)
    pressure = np.where(outside, p_amb, pressure)
    bad = ~np.isfinite(density) | ~np.isfinite(pressure) | ~np.isfinite(speed)
    density = np.where(bad, rho0, density)
    speed = np.where(bad, 0.0, speed)
    pressure = np.where(bad, p_amb, pressure)

    velocity = np.copysign(speed, x_np - float(center))
    floor = float(np.finfo(np.float64).tiny)
    temperature = pressure / np.maximum(density, floor)

    device, dtype = x.device, x.dtype
    return {
        "x": x,
        "density": torch.as_tensor(density, device=device, dtype=dtype),
        "velocity": torch.as_tensor(velocity, device=device, dtype=dtype),
        "pressure": torch.as_tensor(pressure, device=device, dtype=dtype),
        "temperature": torch.as_tensor(temperature, device=device, dtype=dtype),
        "shock_radius": torch.tensor(r2, device=device, dtype=dtype),
    }


def sample(
    x: Tensor,
    t: float,
    *,
    case_id: str,
    gamma: float,
    dx: float | None = None,
    center: float = 2.0,
    rho0: float = 1.0,
    eblast: float | None = None,
    **kwargs: object,
) -> dict[str, Tensor] | None:
    """
    Return the ExactPack Sedov solution at the positions *x* and the time *t*.

    Only the ``default`` and ``kallikounis_2022`` cases have a reference. If *eblast* is
    ``None``, the energy comes from ``energy_from_eq60_cell`` with *dx*. Without *dx*,
    the function takes the mean spacing of *x*. The fields are the planar solution
    mirrored about *center*.

    Args:
        x: The positions, a 1-D tensor in the case's length units.
        t: The elapsed time since the deposit.
        case_id: The id of the case. Any id other than the two above returns ``None``.
        gamma: The specific heat ratio.
        dx: The cell width. ``None`` takes the mean spacing of *x*.
        center: The position of the blast, in the case's length units.
        rho0: The ambient density.
        eblast: The energy of the whole blast. ``None`` takes the energy of one
            [@Kallikounis2022, Eq. 60] center cell.
        **kwargs: Ignored.

    Returns:
        The tensors ``x``, ``density``, ``velocity``, ``pressure``, ``temperature`` and
        ``shock_radius``, with the dtype and device of *x*. ``None`` if the case has no
        reference, or if *eblast* and *dx* are ``None`` and *x* has fewer than two
        points.
    """
    del kwargs
    if case_id not in {"default", "kallikounis_2022"}:
        return None
    if eblast is None:
        if dx is None:
            n = int(x.numel())
            if n < 2:
                return None
            x0 = float(x[0].detach().cpu())
            x1 = float(x[-1].detach().cpu())
            dx = (x1 - x0) / max(n - 1, 1)
        eblast = energy_from_eq60_cell(float(dx), gamma=float(gamma))
    return _sample_sedov_fields(
        x,
        t=float(t),
        eblast=float(eblast),
        rho0=float(rho0),
        gamma=float(gamma),
        center=float(center),
    )


def _plot_fig8_check() -> None:
    """Plot ExactPack Sedov beside the figure 8 screenshots of [@Kallikounis2022]."""
    import sys
    from pathlib import Path

    import matplotlib.pyplot as plt
    from matplotlib import image as mpimg
    from matplotlib.ticker import MultipleLocator

    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    issues = root / "docs" / "notes" / "issues"
    L, N = 4.0, 1600
    dx = L / N
    x = torch.linspace(dx / 2.0, L - dx / 2.0, N, dtype=torch.float64)
    t = 0.001
    # Fig. 8's reference has the shock at about 1.46 and a peak velocity of about 800,
    # which is ExactPack's solution for twice the energy [@Kallikounis2022, Eq. 60] deposits.
    E = 2.0 * energy_from_eq60_cell(dx)
    ref = sample(x, t, case_id="kallikounis_2022", gamma=1.4, dx=dx, eblast=E)
    assert ref is not None
    R = float(ref["shock_radius"])
    rho = ref["density"].numpy()
    u = ref["velocity"].numpy()
    p_scaled = ref["pressure"].numpy() / 1.0e5
    x_np = x.numpy()

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.2), constrained_layout=True)
    paper = [
        ("fig8_density.png", r"Fig. 8 density (paper)"),
        ("fig8_velocity.png", r"Fig. 8 velocity (paper)"),
        ("fig8_pressure.png", r"Fig. 8 pressure (paper)"),
    ]
    for ax, (name, title) in zip(axes[0], paper):
        ax.imshow(mpimg.imread(issues / name))
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    style = dict(color="k", ls="--", lw=1.4)
    axes[1, 0].plot(x_np, rho, **style)
    axes[1, 0].set_ylim(0.0, 6.0)
    axes[1, 0].yaxis.set_major_locator(MultipleLocator(2.0))
    axes[1, 0].set_ylabel(r"$\rho$")
    axes[1, 0].set_title(
        rf"ExactPack $t={t}$  ($\rho_{{\mathrm{{s}}}}={rho.max():.3f}$)"
    )

    axes[1, 1].plot(x_np, u, **style)
    axes[1, 1].set_ylim(-800.0, 800.0)
    axes[1, 1].yaxis.set_major_locator(MultipleLocator(500.0))
    axes[1, 1].set_ylabel(r"$u$")
    axes[1, 1].set_title(
        rf"$R={R:.3f}$, $|u|_{{\max}}={abs(u).max():.1f}$, $E={E:.3g}$"
    )

    axes[1, 2].plot(x_np, p_scaled, **style)
    axes[1, 2].set_ylim(0.0, 8.0)
    axes[1, 2].yaxis.set_major_locator(MultipleLocator(2.0))
    axes[1, 2].set_ylabel(r"$p$")
    axes[1, 2].set_title(rf"$p_{{\max}}/10^{{5}}={p_scaled.max():.2f}$ (Fig. 8 scale)")

    for ax in axes[1]:
        ax.set_xlim(0.0, 4.0)
        ax.xaxis.set_major_locator(MultipleLocator(1.0))
        ax.set_xlabel(r"$x$")
        ax.set_xticks(np.arange(0.0, 4.0 + 0.1, 1.0))

    fig.suptitle(
        "PRE 106 Fig. 8 (top) vs ExactPack planar Sedov at twice Eq. (60)'s energy (bottom)",
        fontsize=12,
    )
    out = issues / "sedov_self_similar_vs_fig8.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"wrote {out}")
    print(
        f"R={R:.4f}  |u|_max={abs(u).max():.1f}  "
        f"ρ_max={rho.max():.3f}  p_max/1e5={p_scaled.max():.3f}"
    )


if __name__ == "__main__":
    _plot_fig8_check()
