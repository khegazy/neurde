# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The sharp Fourier cutoff: `neurde/data/coarse_graining/ops/spectral.py`."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from neurde.data.coarse_graining.ops.spectral import (
    kept_modes,
    spectral_downsample_spatial,
)
from tests.support import strategies as st_k


def test_a_resolved_mode_survives_the_cutoff() -> None:
    """``sin(x) cos(y)`` sits below the 16-point Nyquist: the cutoff only resamples
    it."""
    n = 32
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    xx, yy = np.meshgrid(x, x, indexing="ij")
    out = spectral_downsample_spatial(np.sin(xx) * np.cos(yy), [0, 1], [16, 16])
    x2 = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    xx2, yy2 = np.meshgrid(x2, x2, indexing="ij")

    np.testing.assert_allclose(out, np.sin(xx2) * np.cos(yy2), atol=1e-10)


@pytest.mark.property
@given(field=st_k.periodic_fields())
def test_the_spectral_filter_is_idempotent(field: st_k.PeriodicField) -> None:
    """Filtering to a resolution and filtering the result to it again changes nothing:
    the second pass finds every mode already below the cutoff."""
    rank = len(field.spatial_factors)
    axes = list(range(3, 3 + rank))
    targets = [n // f for n, f in zip(field.values.shape[3:], field.spatial_factors)]

    once = spectral_downsample_spatial(field.values, axes, targets)
    twice = spectral_downsample_spatial(once, axes, targets)

    np.testing.assert_allclose(twice, once, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("n_out", [3, 4, 5, 8, 9])
def test_the_mpi_mask_keeps_the_modes_the_serial_cutoff_keeps(n_out: int) -> None:
    """A single Fourier mode survives the serial cutoff exactly when the mask of the
    MPI cutoff keeps its wavenumber: for an even size the cutoff drops ``+n_out // 2``,
    and for an odd size it keeps the symmetric band."""
    n_in = 16
    k = np.fft.fftfreq(n_in, d=1.0 / n_in)
    cells = np.arange(n_in)
    survives = np.array(
        [
            np.abs(
                spectral_downsample_spatial(
                    np.exp(2j * np.pi * mode * cells / n_in), [0], [n_out]
                )
            ).max()
            > 1e-9
            for mode in k
        ]
    )

    np.testing.assert_array_equal(kept_modes(k, n_out), survives)
    assert survives.sum() == n_out
