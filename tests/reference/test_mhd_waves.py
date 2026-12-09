# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/reference/mhd_waves`: the exact circular Alfvén wave and the linear MHD modes.

The ideal equations are written out here, component by component, and a finite
difference of the field in space and time is held against them. The speeds are held
against the closed forms of the magnetosonic speeds. Nothing here reads the code under
test for its answer.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch
from neurde.reference.mhd_waves import MhdWave, WaveMode, mhd_wave_speeds

GAMMA = 5.0 / 3.0
N = 24
LENGTH = (float(N), float(N))
LO = (0.0, 0.0)
STEP = 1e-3
MODES: list[WaveMode] = ["alfven", "fast", "slow"]


def centres() -> list[torch.Tensor]:
    return [torch.arange(N, dtype=torch.float64) + 0.5] * 2


def wave(mode: WaveMode, *, amplitude: float = 0.5, angle: float = 0.0) -> MhdWave:
    return MhdWave(mode, 1.3, 0.4, 0.9, amplitude, (1, 2), angle)


def conserved(f: dict[str, torch.Tensor]) -> torch.Tensor:
    """``(rho, rho u, E, B)``, shaped ``(*spatial, 8)``."""
    rho, p = f["density"], f["pressure"]
    u, b = f["velocity"], f["magnetic_field"]
    energy = p / (GAMMA - 1.0) + 0.5 * rho * (u * u).sum(-1) + 0.5 * (b * b).sum(-1)
    return torch.cat([rho[..., None], rho[..., None] * u, energy[..., None], b], -1)


def flux(f: dict[str, torch.Tensor], axis: int) -> torch.Tensor:
    """The ideal-MHD flux of `conserved` along an axis of the box."""
    rho, p = f["density"], f["pressure"]
    u, b = f["velocity"], f["magnetic_field"]
    b_sq = (b * b).sum(-1)
    energy = p / (GAMMA - 1.0) + 0.5 * rho * (u * u).sum(-1) + 0.5 * b_sq
    total = p + 0.5 * b_sq
    along_u, along_b = u[..., axis], b[..., axis]
    momentum = rho[..., None] * u * along_u[..., None] - b * along_b[..., None]
    momentum[..., axis] += total
    energy_flux = (energy + total) * along_u - along_b * (u * b).sum(-1)
    induction = along_u[..., None] * b - along_b[..., None] * u
    return torch.cat(
        [
            (rho * along_u)[..., None],
            momentum,
            energy_flux[..., None],
            induction,
        ],
        -1,
    )


def residual(w: MhdWave, t: float = 1.7) -> tuple[torch.Tensor, torch.Tensor]:
    """The residual of ``d_t Q + div F`` by central differences, and ``d_t Q``."""

    def at(shift_axis: int | None, sign: float, dt: float) -> dict[str, torch.Tensor]:
        coords = centres()
        if shift_axis is not None:
            coords[shift_axis] = coords[shift_axis] + sign * STEP
        return w.fields(coords, lo=LO, length=LENGTH, t=t + dt, gamma=GAMMA)

    d_t = (conserved(at(None, 0.0, STEP)) - conserved(at(None, 0.0, -STEP))) / (
        2 * STEP
    )
    div = torch.stack(
        [
            (flux(at(a, 1.0, 0.0), a) - flux(at(a, -1.0, 0.0), a)) / (2 * STEP)
            for a in range(2)
        ]
    ).sum(0)
    return d_t + div, d_t


def test_the_circular_wave_solves_ideal_mhd_at_any_amplitude() -> None:
    """The residual is the truncation of the difference, with the field of the wave as
    large as the uniform one and the box oblique to the wave vector."""
    r, d_t = residual(wave("circular", amplitude=0.9))
    assert float(r.abs().max()) < 1e-6 * float(d_t.abs().max())


@pytest.mark.parametrize("mode", MODES)
def test_a_linear_mode_solves_the_equations_to_second_order(mode: WaveMode) -> None:
    """Halving the amplitude quarters the residual, and the residual is of the order of
    the amplitude times the wave's own rate of change."""
    small, rate = residual(wave(mode, amplitude=1e-3, angle=0.6))
    smaller, _ = residual(wave(mode, amplitude=5e-4, angle=0.6))
    assert float(small.abs().max()) < 2e-3 * float(rate.abs().max())
    ratio = float(small.abs().max()) / float(smaller.abs().max())
    assert ratio == pytest.approx(4.0, rel=0.05)


def test_the_circular_wave_keeps_the_field_and_the_state_uniform() -> None:
    f = wave("circular", amplitude=0.9).fields(
        centres(), lo=LO, length=LENGTH, t=2.3, gamma=GAMMA
    )
    magnitude = f["magnetic_field"].norm(dim=-1)
    assert float(magnitude.max() - magnitude.min()) < 1e-14
    assert float(f["density"].max() - f["density"].min()) == 0.0
    assert float(f["pressure"].max() - f["pressure"].min()) == 0.0
    out_of_plane = f["magnetic_field"][..., 2]
    assert float(out_of_plane.abs().max()) > 0.1


@pytest.mark.parametrize("mode", ["circular", *MODES])
def test_a_wave_has_no_divergence_of_the_field(mode: WaveMode) -> None:
    w = wave(mode, amplitude=0.4, angle=0.0 if mode == "circular" else 0.6)

    def b_at(axis: int, sign: float) -> torch.Tensor:
        coords = centres()
        coords[axis] = coords[axis] + sign * STEP
        return w.fields(coords, lo=LO, length=LENGTH, t=0.4, gamma=GAMMA)[
            "magnetic_field"
        ][..., axis]

    div = torch.stack(
        [(b_at(a, 1.0) - b_at(a, -1.0)) / (2 * STEP) for a in range(2)]
    ).sum(0)
    assert float(div.abs().max()) < 1e-8


@pytest.mark.parametrize("mode", ["circular", *MODES])
def test_a_wave_travels_at_the_speed_of_its_mode(mode: WaveMode) -> None:
    """The field at time ``t`` is the field at 0 carried by ``speed t`` along the wave
    vector, with the speed of the closed forms."""
    angle = 0.0 if mode == "circular" else 0.6
    w = wave(mode, amplitude=0.4, angle=angle)
    fast, alfven, slow = mhd_wave_speeds(1.3, 0.4, 0.9, GAMMA, angle)
    speed = {
        "circular": 0.9 / math.sqrt(1.3),
        "alfven": alfven,
        "fast": fast,
        "slow": slow,
    }[mode]
    assert w.speed(GAMMA) == pytest.approx(speed, rel=1e-14)
    t = 4.1
    k = torch.tensor([1.0 / LENGTH[0], 2.0 / LENGTH[1]], dtype=torch.float64)
    unit = k / k.norm()
    moved = [c - speed * t * float(unit[a]) for a, c in enumerate(centres())]
    now = w.fields(centres(), lo=LO, length=LENGTH, t=t, gamma=GAMMA)
    then = w.fields(moved, lo=LO, length=LENGTH, t=0.0, gamma=GAMMA)
    for name, value in now.items():
        torch.testing.assert_close(
            value, then[name], rtol=0.0, atol=1e-12, msg=lambda m: f"{name}: {m}"
        )


def test_the_magnetosonic_speeds_reduce_along_and_across_the_field() -> None:
    sound, alfven = math.sqrt(GAMMA * 0.4 / 1.3), 0.9 / math.sqrt(1.3)
    along = mhd_wave_speeds(1.3, 0.4, 0.9, GAMMA, 0.0)
    assert along == pytest.approx((max(sound, alfven), alfven, min(sound, alfven)))
    across = mhd_wave_speeds(1.3, 0.4, 0.9, GAMMA, 0.5 * math.pi)
    assert across[0] == pytest.approx(math.hypot(sound, alfven))
    assert across[1:] == pytest.approx((0.0, 0.0), abs=1e-12)


def test_a_wave_is_periodic_in_the_box() -> None:
    w = wave("fast", amplitude=0.3, angle=0.6)
    base = w.fields(centres(), lo=LO, length=LENGTH, t=1.0, gamma=GAMMA)
    wrapped = w.fields(
        [c + LENGTH[0] for c in centres()], lo=LO, length=LENGTH, t=1.0, gamma=GAMMA
    )
    for name, value in base.items():
        torch.testing.assert_close(wrapped[name], value, rtol=0.0, atol=1e-12)


def test_the_signal_speed_is_the_fastest_speed_of_the_state() -> None:
    """The scaling of a case reads ``max(|u| + sqrt(c^2 + |B|^2 / rho))``."""
    w = wave("circular", amplitude=0.9)
    f = w.fields(centres(), lo=LO, length=LENGTH, t=0.0, gamma=GAMMA)
    brute = (
        f["velocity"].norm(dim=-1)
        + torch.sqrt(
            (GAMMA * f["pressure"] + (f["magnetic_field"] ** 2).sum(-1)) / f["density"]
        )
    ).max()
    assert w.signal_speed(GAMMA) == pytest.approx(float(brute), rel=1e-14)


@pytest.mark.parametrize("mode", ["circular", *MODES])
def test_a_scaled_wave_is_the_same_wave_at_the_speed_asked(mode: WaveMode) -> None:
    """The scaling multiplies every speed by one factor: the phase speed and the field."""
    angle = 0.0 if mode == "circular" else 0.6
    w = wave(mode, angle=angle)
    scaled = w.scaled(0.1, GAMMA)
    assert scaled.signal_speed(GAMMA) == pytest.approx(0.1, rel=1e-14)
    factor = 0.1 / w.signal_speed(GAMMA)
    assert scaled.speed(GAMMA) == pytest.approx(factor * w.speed(GAMMA), rel=1e-12)
    assert scaled.density == w.density
    assert scaled.amplitude == w.amplitude


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"density": 0.0}, "density must be positive"),
        ({"pressure": -1.0}, "pressure must be positive"),
        ({"field": 0.0}, "field must be positive"),
        ({"amplitude": 0.0}, "amplitude must be positive"),
        ({"cycles": (0, 0)}, "wave vector"),
        ({"mode": "circular", "angle": 0.3}, "along the wave vector"),
        ({"mode": "fast", "angle": 0.0}, "linear mode needs"),
        ({"mode": "slow", "angle": 0.5 * math.pi}, "linear mode needs"),
    ],
)
def test_a_wave_that_is_not_one_is_refused(
    kwargs: dict[str, object], message: str
) -> None:
    base = wave("circular")
    with pytest.raises(ValueError, match=message):
        replace(base, **kwargs)


def test_a_mesh_with_the_wrong_number_of_axes_is_refused() -> None:
    with pytest.raises(ValueError, match="2 axes"):
        wave("circular").fields(
            centres()[:1], lo=LO[:1], length=LENGTH[:1], t=0.0, gamma=GAMMA
        )
