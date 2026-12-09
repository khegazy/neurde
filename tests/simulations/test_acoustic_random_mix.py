# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`simulations/acoustic/random_mix_{smooth,discontinuous}.yaml`: three sources, each
driven by a different library waveform.

What the cases promise is which waveform drives which source, so the rollout's recorded
gains (`forcing/<control_id>_gain`) are compared with the waveform written out again here.
After accepted step `n` control applies the value for step `n + 1`, at clock `n`, so slot
`i` of the file holds the gain at clock `i + 1`. The grid is shrunk to a few cells: the
gain does not depend on where the source sits.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import h5py
import numpy as np
import pytest
from tests.support.rollout_files import written_rollout

OMEGA = 0.07
RAMP_PERIODS = 3.0
STEPS = 330
"""A little past the ramp-in, `3 * 2 pi / 0.07 = 269` steps."""

Waveform = Callable[[float], float]


def ramp(t: float) -> float:
    duration = RAMP_PERIODS * 2.0 * math.pi / OMEGA
    if t <= 0.0:
        return 0.0
    return 0.5 * (1.0 - math.cos(math.pi * t / duration)) if t < duration else 1.0


def sin_cubed(t: float) -> float:
    return ramp(t) * math.sin(OMEGA * t) ** 3


def tanh_square(t: float) -> float:
    return ramp(t) * math.tanh(3.0 * math.sin(OMEGA * t))


def amplitude_modulated(t: float) -> float:
    """The modulation is at a quarter of the carrier: `0.0175` for `0.07`."""
    return ramp(t) * (1.0 + 0.5 * math.cos(0.0175 * t)) * math.sin(OMEGA * t)


def square(t: float) -> float:
    return ramp(t) * math.copysign(1.0, math.sin(OMEGA * t))


def sawtooth(t: float) -> float:
    cycle = (OMEGA * t / (2.0 * math.pi) + 0.5) % 1.0
    return ramp(t) * (2.0 * cycle - 1.0)


def triangle(t: float) -> float:
    return ramp(t) * (2.0 / math.pi) * math.asin(math.sin(OMEGA * t))


WAVEFORMS: dict[str, dict[str, Waveform]] = {
    "random_mix_smooth": {
        "monopole": sin_cubed,
        "dipole": tanh_square,
        "quadrupole": amplitude_modulated,
    },
    "random_mix_discontinuous": {
        "monopole": square,
        "dipole": sawtooth,
        "quadrupole": triangle,
    },
}


@pytest.fixture(scope="module", params=sorted(WAVEFORMS))
def recorded_gains(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[str, dict[str, np.ndarray]]:
    case: str = request.param
    path = written_rollout(
        f"acoustic/{case}",
        "case.discretization.spatial.grid=[32,32]",
        tmp_path=tmp_path_factory.mktemp(case),
        steps=STEPS,
    )
    with h5py.File(path, "r") as f:
        gains = {
            name: np.asarray(f[f"forcing/{name}_gain"]) for name in WAVEFORMS[case]
        }
    return case, gains


def test_each_source_is_driven_by_its_own_waveform(
    recorded_gains: tuple[str, dict[str, np.ndarray]],
) -> None:
    case, gains = recorded_gains
    for name, waveform in WAVEFORMS[case].items():
        expected = np.array([waveform(float(step + 1)) for step in range(STEPS)])
        np.testing.assert_allclose(gains[name], expected, atol=1e-12, err_msg=name)


def test_the_waveforms_differ_from_each_other_and_are_in_play(
    recorded_gains: tuple[str, dict[str, np.ndarray]],
) -> None:
    """Not a flat or a shared drive: three distinct series, each reaching its full
    amplitude once the ramp is over (the modulated one by `1 + depth`)."""
    _, gains = recorded_gains
    series = list(gains.values())
    for i, first in enumerate(series):
        assert np.abs(first[-60:]).max() > 0.9
        for second in series[i + 1 :]:
            assert not np.allclose(first, second, atol=1e-3)
