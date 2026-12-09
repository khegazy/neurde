# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Ricker-driven Gaussian monopoles (`neurde/reference/acoustic/sources.py`): the Ricker
wavelet matches the ``ricker`` track a case's ``drive.gain`` names
(`neurde.config.track_library.ricker`), and the emitters are what
`tests/reference/acoustic/test_layered.py` and `test_fdtd.py` build the exact field
from."""

from __future__ import annotations

import torch
from neurde.config.track_library import ricker as track_ricker
from neurde.reference.acoustic import Layer
from neurde.reference.acoustic.sources import (
    RECORD_OFFSET,
    gaussian_monopole,
    ricker,
    viscous_monopole,
)

FREQUENCY = 0.02


def test_the_wavelet_matches_the_track_a_case_names_in_drive_gain():
    """A case's ``drive.gain`` with no ``delay`` peaks at ``1.5 / frequency``
    (``periods=1.5``): the production track and this module's vectorized wavelet must
    agree there, not at the test helpers' own default of 2.5 periods."""
    wavelet, _ = ricker(FREQUENCY, periods=1.5)
    times = torch.linspace(-20.0, 200.0, 37, dtype=torch.float64)

    expected = torch.tensor(
        [track_ricker(float(t), frequency=FREQUENCY) for t in times],
        dtype=torch.float64,
    )

    torch.testing.assert_close(wavelet(times), expected)


def test_an_explicit_delay_also_matches_the_track():
    delay = 30.0
    wavelet, _ = ricker(FREQUENCY, periods=delay * FREQUENCY)
    times = torch.linspace(0.0, 100.0, 21, dtype=torch.float64)

    expected = torch.tensor(
        [track_ricker(float(t), frequency=FREQUENCY, delay=delay) for t in times],
        dtype=torch.float64,
    )

    torch.testing.assert_close(wavelet(times), expected)


def test_a_gaussian_monopole_is_centred_where_asked():
    wavelet, _ = ricker(FREQUENCY)
    emitter = gaussian_monopole(
        40.0, wavelet, amplitude=1.0, width=1.5, reach=5, lateral=60.0
    )

    peak = int(emitter.weight.argmax())
    assert float(emitter.depth[peak]) == 40.0
    assert float(emitter.lateral[peak]) == 60.0


def test_a_layers_impedance_scales_a_monopoles_weight():
    wavelet, _ = ricker(FREQUENCY)
    layer = Layer(sound_speed=2.0, density=1.0)

    plain = gaussian_monopole(0.0, wavelet, amplitude=1.0, width=1.5, reach=3)
    scaled = gaussian_monopole(
        0.0, wavelet, amplitude=1.0, width=1.5, reach=3, layer=layer
    )

    torch.testing.assert_close(scaled.weight, plain.weight * layer.sound_speed**2)


def test_a_viscous_monopole_is_two_emitters_at_the_same_nodes():
    layer = Layer(sound_speed=0.5, density=1.0, longitudinal_viscosity=0.2)

    emitters = viscous_monopole(
        10.0, FREQUENCY, amplitude=1.0, width=1.5, layer=layer, reach=4
    )

    assert len(emitters) == 2
    torch.testing.assert_close(emitters[0].depth, emitters[1].depth)
    torch.testing.assert_close(emitters[0].lateral, emitters[1].lateral)
    assert torch.isfinite(emitters[1].weight).all()


def test_record_offset_is_one_step():
    """Record ``i`` of a rollout is the field after ``i + 1`` steps."""
    assert RECORD_OFFSET == 1.0
