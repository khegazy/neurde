# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The shifted-equilibrium shallow-water model against the physics it is built to give.

Reference: [@Hosseini2025]. In lattice units, on a periodic ``nx x 4``
grid with ``g = 0.04`` and ``h_0 = 1``: the gravity-wave celerity is ``c = 0.2`` against a
lattice speed of 0.577.

The viscous stress the model recovers is [@Hosseini2025, Eq. A30]

    ``T = tau P0 (∇u + ∇u^T - (2/D) ∇·u I) + h eta ∇·u I``,   ``h nu = tau P0``,

so a one-dimensional longitudinal wave is damped by ``(nu + eta) k² / 2`` and a shear wave
by ``nu k²``. ``eta`` is ``nu`` for ``P0 = theta_0 h`` and 0 for ``P0 = P`` [@Hosseini2025, Eq. 36]
in two dimensions, unless the case states a ratio.

The decay rates are the continuum ones to a few percent at 32 cells per wavelength, along
the axes and across them. For ``P0 = P`` the correction ``Phi`` cancels a term of size
``3 (g h / 2 - theta_0) ≈ 0.94`` against a viscosity of 0.009, so any ``O(k²)`` error in its
derivative is amplified by ``(1 - 3 theta) / theta ≈ 47``: the lattice difference of
[@Hosseini2025, Eqs. 51 and 53] gave ``1.45`` of the exact rate at 32 cells, ``1.38`` and ``2.4``
for oblique shear and sound waves. ``LatticeStencil.axis_derivative`` is what removes it.
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.physics_schemes.shallow_water.shifted import (
    max_stable_celerity,
    max_stable_speed,
)
from tests.support.solvers import (
    fresh_solver_for,
    rollout_from_observables,
    startup_validation_report,
)

NY = 4
CELERITY = 0.2
VISCOSITY = {"lattice": 0.15, "hydrostatic": 0.009}
"""A kinematic viscosity giving ``tau = 1/2 + nu / (P0 / h) = 0.95`` at ``h = 1`` for
each split (``P0 / h`` is 1/3 and ``g / 2 = 0.02``), so the two are compared at one
relaxation time."""
REFERENCE_BULK_RATIO = {"lattice": 1.0, "hydrostatic": 0.0}


def wavenumber(nx: int) -> float:
    return 2 * math.pi / nx


def column(nx: int) -> torch.Tensor:
    return torch.arange(nx, dtype=torch.float64).view(nx, 1)


def swe_run(
    height: torch.Tensor,
    velocity: torch.Tensor,
    *,
    steps: int,
    viscosity: float,
    split: str = "lattice",
    bulk_ratio: float | None = None,
    gravity: float = 0.04,
) -> dict[str, torch.Tensor]:
    """The recorded ``height`` ``(t, x, y)`` and ``velocity`` ``(t, d, x, y)`` of a
    periodic run; time index ``j`` is step ``j + 1``."""
    nx, ny = height.shape[2:]
    overrides = [
        f"case.discretization.spatial.grid=[{nx},{ny}]",
        f"case.discretization.temporal.grid={steps}",
        f"case.physics.parameters.gravity={gravity}",
        "~case.physics.parameters.reynolds",
        f"+case.physics.parameters.kinematic_viscosity={viscosity}",
        f"+case.physics.parameters.pressure_split={split}",
        "io.save_every_n=1",
    ]
    if bulk_ratio is not None:
        overrides.append(f"+case.physics.parameters.bulk_viscosity_ratio={bulk_ratio}")
    solver = fresh_solver_for("testing/minimal_swe", *overrides)
    results = rollout_from_observables(
        solver, {"height": height, "velocity": velocity}, steps=steps
    )
    return {
        "height": results["height"][0, 0],
        "velocity": results["velocity"][0].transpose(0, 1),
    }


def standing_wave(nx: int, amplitude: float) -> tuple[torch.Tensor, torch.Tensor]:
    height = (1.0 + amplitude * torch.cos(wavenumber(nx) * column(nx))).expand(
        1, 1, nx, NY
    )
    return height.clone(), torch.zeros(1, 2, nx, NY, dtype=torch.float64)


def mode_cos(field: torch.Tensor) -> torch.Tensor:
    """The ``cos(kx)`` coefficient of ``field`` ``(t, x, y)``, averaged over ``y``."""
    nx = field.shape[1]
    cosine = torch.cos(wavenumber(nx) * column(nx))
    return (2 / nx) * (field * cosine).sum(dim=1).mean(dim=-1)


def mode_amplitude(field: torch.Tensor) -> torch.Tensor:
    """``sqrt(S² + C²)`` of the ``k`` mode, insensitive to where advection put its
    phase."""
    nx = field.shape[1]
    sine = torch.sin(wavenumber(nx) * column(nx))
    s = (2 / nx) * (field * sine).sum(dim=1).mean(dim=-1)
    return torch.sqrt(s**2 + mode_cos(field) ** 2)


def extremum_near(series: torch.Tensor, step: float, *, half_width: int = 4) -> float:
    """``|series|`` at its extremum within ``half_width`` of *step* (series index = step - 1)."""
    centre = round(step) - 1
    return float(series[centre - half_width : centre + half_width + 1].abs().max())


def wave_damping(
    split: str, bulk_ratio: float | None, nx: int, nu: float
) -> tuple[float, float]:
    """The measured and the expected amplitude decay rate of a gravity wave."""
    k = wavenumber(nx)
    eta_over_nu = REFERENCE_BULK_RATIO[split] if bulk_ratio is None else bulk_ratio
    expected = 0.5 * (1.0 + eta_over_nu) * nu * k**2
    period = 2 * math.pi / math.sqrt((CELERITY * k) ** 2 - expected**2)
    height, velocity = standing_wave(nx, 0.002)

    run = swe_run(
        height,
        velocity,
        steps=int(period) + 10,
        viscosity=nu,
        split=split,
        bulk_ratio=bulk_ratio,
    )

    amplitude = mode_cos(run["height"])
    half = extremum_near(amplitude, period / 2)
    full = extremum_near(amplitude, period)
    return math.log(half / full) / (period / 2), expected


@pytest.mark.parametrize("split", ["lattice", "hydrostatic"])
def test_a_nonlinear_wave_conserves_mass_and_momentum(split: str) -> None:
    """
    ``sum h`` and ``sum h u`` are constant to round-off at a 30 % amplitude.

    ``sum F = 0`` on a periodic grid (a gradient), and the startup shift keeps the
    momentum definition ``sum c f + F / 2`` from injecting any.
    """
    height, velocity = standing_wave(64, 0.3)

    run = swe_run(height, velocity, steps=100, viscosity=VISCOSITY[split], split=split)

    mass = run["height"].sum(dim=(1, 2))
    momentum = (run["height"].unsqueeze(1) * run["velocity"]).sum(dim=(2, 3))
    assert float((mass - float(height.sum())).abs().max()) < 1e-10
    assert float(momentum.abs().max()) < 1e-10


@pytest.mark.parametrize("split", ["lattice", "hydrostatic"])
def test_a_gravity_wave_travels_at_the_celerity(split: str) -> None:
    """
    A standing wave's ``cos(kx)`` mode first crosses zero where ``cos(w t) + (G / w) sin(w t)
    = 0``, ``w² = c² k² - G²``: at ``T / 4`` for no damping.

    Only ``theta_0 h`` (Case A) or ``P`` (Case B) is in the equilibrium; the celerity
    ``sqrt(g h)`` of the full pressure ``g h² / 2`` is recovered either way
    [@Hosseini2025, Sec. II B].
    """
    nx, nu = 64, VISCOSITY[split]
    k = wavenumber(nx)
    height, velocity = standing_wave(nx, 0.01)

    run = swe_run(height, velocity, steps=120, viscosity=nu, split=split)

    amplitude = mode_cos(run["height"])
    j = int(torch.nonzero(amplitude < 0)[0])
    crossing = j + float(amplitude[j - 1]) / (
        float(amplitude[j - 1]) - float(amplitude[j])
    )
    damping = 0.5 * (1.0 + REFERENCE_BULK_RATIO[split]) * nu * k**2
    omega = math.sqrt((CELERITY * k) ** 2 - damping**2)
    expected = (math.pi - math.atan(omega / damping)) / omega
    assert crossing == pytest.approx(expected, rel=0.01)


@pytest.mark.parametrize(
    ("split", "bulk_ratio"),
    [("lattice", None), ("lattice", 0.0), ("hydrostatic", None), ("hydrostatic", 1.0)],
)
def test_a_gravity_wave_is_damped_by_the_shear_and_the_bulk_viscosity(
    split: str, bulk_ratio: float | None
) -> None:
    """
    The amplitude decays at ``(nu + eta) k² / 2`` [@Hosseini2025, Eq. A30], one-
    dimensional.

    ``eta`` is the reference pressure's own for no stated ratio (``nu`` for Case A, 0 for
    Case B), and the ratio's when stated: the second term of the correction ``Phi``
    [@Hosseini2025, Eq. 26] is what moves it.
    """
    measured, expected = wave_damping(split, bulk_ratio, 128, VISCOSITY[split])

    assert measured == pytest.approx(expected, rel=0.05)


@pytest.mark.parametrize("split", ["lattice", "hydrostatic"])
def test_the_damping_is_exact_at_32_cells_a_wavelength(split: str) -> None:
    """
    Within 5 % of ``(nu + eta) k² / 2`` at ``nx = 32``.

    Case B was at 1.45 of it with the
    lattice difference in ``Phi``: its cancellation of 0.94 against ``nu = 0.009``
    amplified the derivative's ``k² / 6`` error by 47.
    """
    measured, expected = wave_damping(split, None, 32, VISCOSITY[split])

    assert measured == pytest.approx(expected, rel=0.05)


@pytest.mark.parametrize("split", ["lattice", "hydrostatic"])
def test_an_oblique_shear_wave_decays_at_the_viscosity(split: str) -> None:
    """
    ``nu |k|²`` for a shear wave along the diagonal of a 32 x 32 grid, to 2 %.

    Case B was
    at 1.37 of it with the lattice difference in ``Phi``, 1.0 on the axes.
    """
    n, nu = 32, VISCOSITY[split]
    k = wavenumber(n)
    phase = k * (column(n) + column(n).view(1, n))
    velocity = torch.zeros(1, 2, n, n, dtype=torch.float64)
    velocity[:, 0] = 0.01 * torch.sin(phase) / math.sqrt(2)
    velocity[:, 1] = -velocity[:, 0]
    height = torch.ones(1, 1, n, n, dtype=torch.float64)

    run = swe_run(height, velocity, steps=400, viscosity=nu, split=split)

    along = run["velocity"][:, 0] - run["velocity"][:, 1]
    sine = (2 / n**2) * (along * torch.sin(phase)).sum(dim=(1, 2))
    cosine = (2 / n**2) * (along * torch.cos(phase)).sum(dim=(1, 2))
    amplitude = torch.hypot(sine, cosine)
    measured = math.log(float(amplitude[99]) / float(amplitude[399])) / 300
    assert measured == pytest.approx(nu * 2 * k**2, rel=0.02)


@pytest.mark.parametrize(
    ("split", "background"),
    [
        ("lattice", 0.0),
        ("lattice", 0.1),
        ("lattice", 0.2),
        ("hydrostatic", 0.0),
        ("hydrostatic", 0.1),
    ],
)
def test_a_shear_wave_decays_at_the_viscosity_whatever_the_flow(
    split: str, background: float
) -> None:
    """
    ``nu k²`` at rest and in a flow, to 1 %: the Galilean invariance of the dissipation
    [@Hosseini2025, Fig. 4], which the correction ``Phi`` is there to give.

    The model of [@Zhou2002] decayed at 0.970 of ``nu k²`` at ``u = 0.1`` and 0.880 at 0.2 (and
    blew up at 0.3) on the same wave. The backgrounds stop at the speed each split was
    stable at (``max_stable_speed``).
    """
    nx, nu = 64, VISCOSITY[split]
    height = torch.ones(1, 1, nx, NY, dtype=torch.float64)
    velocity = torch.zeros(1, 2, nx, NY, dtype=torch.float64)
    velocity[:, 0] = background
    velocity[:, 1] = (0.01 * torch.sin(wavenumber(nx) * column(nx))).expand(1, nx, NY)

    run = swe_run(height, velocity, steps=400, viscosity=nu, split=split)

    amplitude = mode_amplitude(run["velocity"][:, 1])
    measured = math.log(float(amplitude[99]) / float(amplitude[399])) / 300
    assert measured == pytest.approx(nu * wavenumber(nx) ** 2, rel=0.01)


def dam_break(nx: int, low: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Still water of depth 1 on ``[nx/4, 3nx/4]`` and ``low`` outside, edges
    ``tanh(x/1.5)``."""
    x = column(nx)
    inside = 0.5 * (torch.tanh((x - nx / 4) / 1.5) - torch.tanh((x - 3 * nx / 4) / 1.5))
    height = (low + (1.0 - low) * inside).expand(1, 1, nx, NY).clone()
    return height, torch.zeros(1, 2, nx, NY, dtype=torch.float64)


def stoker_plateau(gravity: float, low: float) -> tuple[float, float, float]:
    """``(h_m, |u_m|, shock speed)`` of the shallow-water Riemann problem ``1 |
    low``."""

    def mismatch(h_m: float) -> float:
        rarefaction = 2 * (math.sqrt(gravity) - math.sqrt(gravity * h_m))
        shock = (h_m - low) * math.sqrt(gravity * (h_m + low) / (2 * h_m * low))
        return rarefaction - shock

    lo, hi = low, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if mismatch(lo) * mismatch(mid) > 0 else (lo, mid)
    h_m = 0.5 * (lo + hi)
    u_m = 2 * (math.sqrt(gravity) - math.sqrt(gravity * h_m))
    return h_m, u_m, h_m * u_m / (h_m - low)


@pytest.mark.parametrize(
    ("split", "celerity"), [("lattice", 1.0), ("hydrostatic", 0.7)]
)
def test_the_dam_break_plateau_is_exact_past_the_lattice_sound_speed(
    split: str, celerity: float
) -> None:
    """
    The depth and speed between the shock and the rarefaction tail match the solution of [@Stoker1957]
    to 1 % at 1.0 cells per step (Case A) and 0.7 (Case B), both past ``sqrt(theta_0) =
    0.577``: the lattice sound speed is not the limit of this model.

    Measured to 0.3 % up to 1.5 (A) and 0.85 (B) in ``docs/kinetic-theory/shallow.qmd``.
    """
    gravity, nx, low = celerity**2, 256, 0.5
    theta = 1 / 3 if split == "lattice" else gravity / 2
    steps = int(40 / celerity)
    h_m, u_m, shock = stoker_plateau(gravity, low)
    height, velocity = dam_break(nx, low)
    overrides = [
        f"case.discretization.spatial.grid=[{nx},{NY}]",
        f"case.discretization.temporal.grid={steps}",
        f"case.physics.parameters.gravity={gravity}",
        "~case.physics.parameters.reynolds",
        f"+case.physics.parameters.kinematic_viscosity={0.1 * theta}",
        f"+case.physics.parameters.pressure_split={split}",
        "io.save_every_n=1",
    ]
    solver = fresh_solver_for("testing/minimal_swe", *overrides)
    results = rollout_from_observables(
        solver, {"height": height, "velocity": velocity}, steps=steps
    )

    assert solver.rollout_stats.accepted_steps == steps
    depth = results["height"][0, 0, -1].mean(-1)
    speed = -results["velocity"][0, 0, -1].mean(-1)
    shock_edge = nx / 4 - shock * steps
    tail_edge = nx / 4 + (math.sqrt(gravity * h_m) - u_m) * steps
    middle = round(0.5 * (shock_edge + tail_edge))
    assert float(depth[middle - 2 : middle + 3].mean()) == pytest.approx(h_m, rel=0.01)
    assert float(speed[middle - 2 : middle + 3].mean()) == pytest.approx(u_m, rel=0.01)


def noise_grows(
    split: str, tau: float, celerity: float, background: float, *, steps: int = 300
) -> bool:
    """Whether 1e-3 white noise on a uniform flow of speed *background* at wave speed
    *celerity* and relaxation time *tau* (at ``h = 1``) grows tenfold, goes non-finite,
    or stops the run early, in *steps* steps of a 32 x 32 box."""
    n, amplitude = 32, 1e-3
    generator = torch.Generator().manual_seed(1)
    gravity = celerity**2
    theta = 1 / 3 if split == "lattice" else gravity / 2
    height = 1.0 + amplitude * torch.randn(1, 1, n, n, generator=generator).double()
    velocity = amplitude * torch.randn(1, 2, n, n, generator=generator).double()
    velocity[:, 0] += background

    run = swe_run(
        height,
        velocity,
        steps=steps,
        viscosity=(tau - 0.5) * theta,
        split=split,
        gravity=gravity,
    )

    last = run["height"][-1]
    return (
        run["height"].shape[0] < steps
        or not bool(torch.isfinite(last).all())
        or float((last - last.mean()).std()) > 10 * float(height.std())
    )


@pytest.mark.parametrize(
    ("split", "tau", "celerity", "background"),
    [
        ("lattice", 0.6, 1.0, 0.2),
        ("lattice", 0.505, 1.0, 0.0),
        ("hydrostatic", 0.505, 0.4, 0.0),
        ("hydrostatic", 0.52, 0.5, 0.02),
        ("hydrostatic", 0.6, 0.65, 0.1),
        ("hydrostatic", 0.95, 0.8, 0.1),
        ("hydrostatic", 0.95, 1.0, 0.0),
    ],
)
def test_noise_does_not_grow_at_the_stable_limits(
    split: str, tau: float, celerity: float, background: float
) -> None:
    """The points ``max_stable_celerity`` and ``max_stable_speed`` allow."""
    assert celerity <= max_stable_celerity(split, tau, background)
    assert background <= max_stable_speed(split, celerity, tau) + 1e-9

    assert not noise_grows(split, tau, celerity, background)


@pytest.mark.parametrize(
    ("split", "tau", "celerity", "background"),
    [
        ("lattice", 0.6, 1.4, 0.0),
        ("lattice", 0.6, 0.2, 0.45),
        ("hydrostatic", 0.52, 0.67, 0.0),
        ("hydrostatic", 0.6, 0.9, 0.0),
        ("hydrostatic", 0.52, 0.2, 0.03),
        ("hydrostatic", 0.6, 0.8, 0.1),
        ("hydrostatic", 0.95, 0.8, 0.2),
    ],
)
def test_noise_grows_past_the_stable_limits(
    split: str, tau: float, celerity: float, background: float
) -> None:
    """
    The linear growth per step of each is 0.03 to 0.4 (the exact linearized step), so
    1e-3 noise has grown tenfold in 300 steps.

    ``hydrostatic`` at ``tau = 0.52`` fails at
    0.67, where the single constant 0.7 of an earlier version allowed it.
    """
    assert celerity >= max_stable_celerity(split, tau) or background > max_stable_speed(
        split, celerity, tau
    )

    assert noise_grows(split, tau, celerity, background)


@pytest.mark.parametrize(("celerity", "warns"), [(0.67, True), (0.4, False)])
def test_the_startup_checks_warn_past_the_stable_celerity_of_its_time_scale(
    celerity: float, warns: bool
) -> None:
    """``hydrostatic`` at ``tau = 0.52`` is stable to 0.62: 0.67 warns, where the
    constant 0.7 of an earlier version did not."""
    gravity = celerity**2
    overrides = [
        "case.discretization.spatial.grid=[16,16]",
        f"case.physics.parameters.gravity={gravity}",
        "~case.physics.parameters.reynolds",
        f"+case.physics.parameters.kinematic_viscosity={0.02 * gravity / 2}",
        "+case.physics.parameters.pressure_split=hydrostatic",
    ]

    report = startup_validation_report(
        fresh_solver_for("testing/minimal_swe", *overrides)
    )

    assert report is not None
    (row,) = [r for r in report.results if r.name == "wave celerity limit"]
    assert (row.status == "WARN") is warns


@pytest.mark.parametrize(
    ("overrides", "warns"),
    [((), False), (("+case.physics.parameters.pressure_split=hydrostatic",), True)],
    ids=("lattice", "hydrostatic"),
)
def test_the_startup_checks_warn_past_the_stable_reference_speed_of_the_split(
    overrides: tuple[str, ...], warns: bool
) -> None:
    """The reference velocity of ``minimal_swe`` (0.045 cells a step) is inside the
    limit of the ``lattice`` split (0.2) and past that of ``hydrostatic`` at its
    relaxation time (0.021)."""
    report = startup_validation_report(
        fresh_solver_for("testing/minimal_swe", *overrides)
    )

    assert report is not None
    (row,) = [r for r in report.results if r.name == "reference velocity limit"]
    assert (row.status == "WARN") is warns
