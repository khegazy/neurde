# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Waves that meet one interface of the acoustic medium
(``neurde/physics_schemes/acoustic/interface.py``), and the exact answer they are
compared with.

A medium is two layers of ``(n, density, tau)``: the speed in lattice sound speeds, the
density and the BGK relaxation time (nearly inviscid unless a layer says otherwise; the exact
reference is the Kelvin-Voigt layer of that time). The interface lies between cells ``x0 - 1`` and
``x0``, at ``x0 - 1/2``, so a node on it belongs to the layer below as in the exact
reference.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from neurde.config.common.sources import MultipoleSourceConfig
from neurde.reference.acoustic import Interface, Layer, LayeredHalfSpace, solve
from neurde.units.relaxation import viscous_time_of
from tests.support.acoustic_reference import viscous_monopole
from tests.support.acoustic_standing_wave import SOUND_SPEED, THETA_0
from tests.support.cases import compose_case, set_multipole_sources
from tests.support.solvers import build_solver, rollout_from_observables

TAU = 0.505
"""Close to inviscid, so the pulses are not damped on the way."""

CUBIC = ("solver.interpolation.degree=3",)
"""The kernel that interpolates a fractional link scale: the default linear one damps the
wave about as much as the viscosity does."""


@dataclass(frozen=True, slots=True)
class Medium:
    """One layer: its link scale ``n = c / c_s``, its rest density and relaxation time."""

    n: float
    density: float = 1.0
    tau: float = TAU

    @property
    def impedance(self) -> float:
        return self.density * self.n

    @property
    def sound_speed(self) -> float:
        return self.n * SOUND_SPEED

    @property
    def pressure_per_density(self) -> float:
        """``c^2``: the pressure of a unit density perturbation here (``p = c^2 rho'``),
        the stiffness the physics records the pressure in."""
        return self.sound_speed**2

    @property
    def viscosity(self) -> float:
        """The kinematic viscosity of this layer's relaxation time: ``nu = c^2 (tau - 1/2)``."""
        return viscous_time_of(self.tau) * self.pressure_per_density

    @property
    def exact(self) -> Layer:
        """The layer of the exact reference that this medium's lattice represents."""
        return Layer.relaxing(self.sound_speed, self.density, self.tau)


def reflection(upper: Medium, lower: Medium) -> float:
    """The pressure reflection coefficient at normal incidence, ``(Z_2 - Z_1) / (Z_1 + Z_2)``."""
    return (lower.impedance - upper.impedance) / (upper.impedance + lower.impedance)


def layered(upper: Medium, lower: Medium, x0: int, ramp: int = 0) -> str:
    """The case override for *upper* above *lower*, with the interface at *x0*, or, with
    a *ramp*, a layer between them that goes linearly from one to the other over *ramp*
    cells about *x0*."""

    def layer(medium: Medium, end: Medium | None = None) -> str:
        ends = (
            ""
            if end is None
            else f", fluid_sound_speed_end: {end.n * SOUND_SPEED!r}, "
            f"density_end: {end.density!r}"
        )
        return (
            f"{{fluid_sound_speed: {medium.n * SOUND_SPEED!r}, "
            f"density: {medium.density!r}, "
            f"kinematic_viscosity: {medium.viscosity!r}{ends}}}"
        )

    if ramp:
        first, last = x0 - ramp // 2, x0 + ramp // 2
        return (
            f"++case.physics.parameters.medium={{axis: 0, interfaces: [{first}, {last}], "
            f"layers: [{layer(upper)}, {layer(upper, lower)}, {layer(lower)}]}}"
        )
    return (
        f"++case.physics.parameters.medium={{axis: 0, interfaces: [{x0}], "
        f"layers: [{layer(upper)}, {layer(lower)}]}}"
    )


def at_rest(
    upper: Medium, lower: Medium, x0: int, grid: tuple[int, int], ramp: int = 0
):
    """``(rho_0, n)`` of `layered` over *grid*, each ``(depth, lateral)``."""
    depth = torch.arange(grid[0], dtype=torch.float64)[:, None]
    ones = torch.ones(1, grid[1], dtype=torch.float64)
    along = ((depth - (x0 - ramp // 2)) / max(ramp, 1)).clamp(0.0, 1.0)
    if not ramp:
        along = (depth >= x0).double()
    return (
        (upper.density + (lower.density - upper.density) * along) * ones,
        (upper.n + (lower.n - upper.n) * along) * ones,
    )


@dataclass(frozen=True, slots=True)
class Packet:
    """What crossed the interface, per unit of the incident pressure."""

    reflected: float
    """The pressure of the reflected packet: signed at normal incidence, its amplitude
    for a wave with a carrier."""

    transmitted: float
    """The pressure amplitude of the transmitted packet."""

    reflected_late: float
    """Cells the reflected pulse is behind where the exact solution has it (NaN for a
    wave with a carrier, whose centre moves at the cosine of its angle)."""

    transmitted_late: float
    """The same for the transmitted pulse: negative is early. Over a ramp it is behind
    where its rays put it, ``int dz / c(z)`` across the ramp (NaN for a wave with a
    carrier)."""


def packet(
    upper: Medium,
    lower: Medium,
    *,
    lateral_mode: int = 0,
    lateral: int = 40,
    depth: int = 900,
    amplitude: float = 1.0e-4,
    width: float = 24.0,
    ramp: int = 0,
    overrides: Sequence[str] = CUBIC,
) -> Packet:
    """
    The wave packet that crosses the interface, measured once both parts are clear of it
    (half a width from it; their centres are 3.5 widths away).

    The packet is a Gaussian pulse travelling along the depth, or with *lateral_mode*
    periods across a width of 40 cells a wave of ``cos(k_x x + k_y y)`` under that
    envelope, a wavelength of 40 cells along the depth: the lateral wave number is the
    same on both sides.
    """
    lateral = lateral if lateral_mode else 4
    x0, start = depth // 2, depth // 4
    k_x = 2.0 * math.pi / 40.0 if lateral_mode else 0.0
    k_y = 2.0 * math.pi * lateral_mode / lateral
    angle = math.atan2(k_y, k_x)
    clearance = 3.5 * width
    slowest = SOUND_SPEED * min(upper.n, lower.n) * math.cos(angle)
    mean = SOUND_SPEED * (upper.n + lower.n) / 2.0 * math.cos(angle)
    steps = int(
        (x0 - ramp // 2 - start) / (SOUND_SPEED * upper.n * math.cos(angle))
        + ramp / mean
        + clearance / slowest
    )
    run_cfg = compose_case(
        "testing/minimal",
        [
            "~case.physics.forcing_term",
            f"case.discretization.spatial.grid=[{depth},{lateral}]",
            f"case.discretization.temporal.grid={steps}",
            f"++case.physics.parameters.kinematic_viscosity={viscous_time_of(TAU) * THETA_0!r}",
            f"++case.physics.parameters.reference.density={upper.density!r}",
            layered(upper, lower, x0, ramp),
            *overrides,
        ],
    )
    solver, _ = build_solver(run_cfg)
    rho0, n = at_rest(upper, lower, x0, (depth, lateral), ramp)
    x = torch.arange(depth, dtype=torch.float64)[:, None]
    y = torch.arange(lateral, dtype=torch.float64)[None, :]
    wave = (
        amplitude
        * torch.exp(-((x - start) ** 2) / (2.0 * width**2))
        * torch.cos(k_x * x + k_y * y)
    )
    along = n * SOUND_SPEED * wave / rho0
    out = rollout_from_observables(
        solver,
        {
            "density": (rho0 + wave)[None, None],
            "velocity": torch.stack([along * math.cos(angle), along * math.sin(angle)])[
                None
            ],
            "temperature": torch.full(
                (1, 1, depth, lateral), THETA_0, dtype=torch.float64
            ),
        },
        steps=steps,
        equilibrium_start=True,
    )
    phase = np.exp(-1j * k_y * np.arange(lateral))[None, :]

    def amplitude_over_depth(field: torch.Tensor) -> np.ndarray:
        """The lateral Fourier amplitude of *field* at each depth."""
        scale = 2.0 if lateral_mode else 1.0
        return scale * (field.numpy() * phase).mean(axis=1)

    pressure = amplitude_over_depth(out["pressure"][0, 0, -1])
    clear = int(width / 2) + ramp // 2
    reflected = slice(None, x0 - clear)
    incident = upper.pressure_per_density * amplitude

    def peak(region: slice) -> float:
        """The position of the largest pressure, by a parabola through its
        neighbours."""
        magnitude = np.abs(pressure[region])
        k = int(magnitude.argmax())
        before, centre, after = magnitude[k - 1 : k + 2]
        shift = 0.5 * (before - after) / (before - 2.0 * centre + after)
        return (region.start or 0) + k + shift

    interface = x0 - 0.5
    fast, slow = SOUND_SPEED * upper.n, SOUND_SPEED * lower.n
    since_hit = steps - (interface - start) / fast
    if lateral_mode:
        late = (math.nan, math.nan)
    elif ramp:
        first, last = x0 - ramp // 2, x0 + ramp // 2
        crossing = (
            ramp / fast
            if lower.n == upper.n
            else ramp / (slow - fast) * math.log(lower.n / upper.n)
        )
        since_crossed = steps - (first - start) / fast - crossing
        late = (math.nan, (last + slow * since_crossed) - peak(slice(x0 + clear, None)))
    else:
        late = (
            peak(reflected) - (interface - fast * since_hit),
            (interface + slow * since_hit) - peak(slice(x0 + clear, None)),
        )
    return Packet(
        reflected=float(
            pressure[reflected][np.abs(pressure[reflected]).argmax()].real / incident
        )
        if not lateral_mode
        else float(np.abs(pressure[reflected]).max() / incident),
        transmitted=float(np.abs(pressure[x0 + clear :]).max() / incident),
        reflected_late=late[0],
        transmitted_late=late[1],
    )


def point_source_error(
    upper: Medium,
    lower: Medium,
    *,
    steps: int,
    depth: int,
    lateral: int,
    source_depth: int,
    x0: int,
    frequency: float = 0.02,
    amplitude: float = 1.0e-3,
    lossless: bool = False,
) -> float:
    """
    The relative error of the physics' pressure against the exact field of the same
    Ricker monopole over the interface, over the time series at five receivers about the
    source and the interface. The exact layers are Kelvin-Voigt ones of the media's
    relaxation times, or, with *lossless*, the same speeds and densities without loss.

    The source is a Gaussian of width 4 cells in a layer of ``n = 2`` (2 in a layer of
    ``n = 1``), which is as wide in links; *steps* stops the pulse short of the walls,
    which a faster layer reaches sooner.
    """
    source_lateral = lateral // 2
    width = 2.0 * upper.n
    source = MultipoleSourceConfig(
        type="monopole",
        control_id="source",
        position=[source_depth + 0.5, source_lateral + 0.5],  # the middle of the cell
        amplitude=amplitude,
        width=width,
        drive={
            "gain": {
                "type": "ricker",
                "frequency": frequency,
                "delay": 2.5 / frequency,
            }
        },
    )
    run_cfg = compose_case(
        "acoustic/dipole",
        [
            f"case.discretization.spatial.grid=[{depth},{lateral}]",
            f"case.discretization.temporal.grid={steps}",
            f"++case.physics.parameters.kinematic_viscosity={viscous_time_of(upper.tau) * THETA_0!r}",
            layered(upper, lower, x0),
        ],
    )
    set_multipole_sources(run_cfg, [source])
    solver, _ = build_solver(run_cfg)
    rho0, _ = at_rest(upper, lower, x0, (depth, lateral))
    out = rollout_from_observables(
        solver,
        {
            "density": rho0[None, None],
            "velocity": torch.zeros(1, 2, depth, lateral, dtype=torch.float64),
            "temperature": torch.full(
                (1, 1, depth, lateral), THETA_0, dtype=torch.float64
            ),
        },
        steps=steps,
    )
    receivers = [
        (source_depth - 20, source_lateral + 10),
        (source_depth, source_lateral + 35),
        (x0 + 25, source_lateral),
        (x0 + 40, source_lateral + 12),
        (x0 + 30, source_lateral - 15),
    ]
    pressure = out["pressure"][0, 0].double().numpy()
    measured = np.stack([pressure[:, d, y] for d, y in receivers], axis=1)

    source_layer = (
        Layer(upper.n * SOUND_SPEED, upper.density) if lossless else upper.exact
    )
    emitters = viscous_monopole(
        source_depth,
        frequency,
        amplitude=amplitude,
        layer=source_layer,
        width=width,
        reach=int(6 * width),
        lateral=source_lateral,
    )
    top = Layer(upper.n * SOUND_SPEED, upper.density) if lossless else upper.exact
    bottom = Layer(lower.n * SOUND_SPEED, lower.density) if lossless else lower.exact
    exact = solve(
        LayeredHalfSpace(top, Interface(x0 - 0.5, bottom)),
        emitters,
        shape=(depth, lateral),
        dx=1.0,
        dt=1.0,
        steps=steps,
        receivers=receivers,
    ).receivers.numpy()
    return float(np.linalg.norm(measured - exact) / np.linalg.norm(exact))


def packet_extremes(
    upper: Medium,
    lower: Medium,
    *,
    steps: int,
    depth: int = 160,
    amplitude: float = 1.0e-4,
    width: float = 12.0,
    overrides: Sequence[str] = CUBIC,
) -> tuple[float, float]:
    """
    The largest pressure, over the whole run and over its last quarter, of a Gaussian
    pulse in a box periodic on both axes, with *upper* in its first half and *lower* in
    its second, per unit of the pulse's own: a growth is a number above one.

    The last quarter's is a largest too, not a snapshot that may fall where the pulse's
    reflections cancel.
    """
    run_cfg = compose_case(
        "testing/minimal",
        [
            "~case.physics.forcing_term",
            f"case.discretization.spatial.grid=[{depth},4]",
            f"case.discretization.temporal.grid={steps}",
            f"++case.physics.parameters.kinematic_viscosity={viscous_time_of(TAU) * THETA_0!r}",
            f"++case.physics.parameters.reference.density={upper.density!r}",
            layered(upper, lower, depth // 2),
            *overrides,
        ],
    )
    solver, _ = build_solver(run_cfg)
    rho0, n = at_rest(upper, lower, depth // 2, (depth, 4))
    x = torch.arange(depth, dtype=torch.float64)[:, None]
    wave = amplitude * torch.exp(-((x - depth // 4) ** 2) / (2.0 * width**2))
    along = n * SOUND_SPEED * wave / rho0
    out = rollout_from_observables(
        solver,
        {
            "density": (rho0 + wave)[None, None],
            "velocity": torch.stack([along, torch.zeros_like(along)])[None],
            "temperature": torch.full((1, 1, depth, 4), THETA_0, dtype=torch.float64),
        },
        steps=steps,
        equilibrium_start=True,
    )
    pressure = out["pressure"][0, 0].abs().amax(dim=(1, 2))
    incident = upper.pressure_per_density * amplitude
    late = pressure[-(steps // 4) :]
    return float(pressure.max() / incident), float(late.max() / incident)
