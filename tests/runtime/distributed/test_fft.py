# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/runtime/distributed/fft.py`: the index algebra of a distributed spectral field,
and its single-rank round trip.

The mode indices are pure functions pinned by property (the partner of a partner is the
mode itself; the flat index is numpy's own ravel); the frequency grid is compared with
numpy's `fftfreq`; the transform round trip needs the optional ``spectral`` extra.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from neurde.runtime.distributed.fft import (
    global_mode_index,
    local_fftfreq_grid,
    partner_mode_index,
    redistribute_from_lbm_brick,
    redistribute_to_lbm_brick,
)
from neurde.runtime.distributed.layout import DomainDecomposition
from tests.support import strategies as st_k


@pytest.mark.property
@given(mode=st_k.fft_axis_modes())
def test_the_partner_of_the_partner_mode_is_the_mode_itself(
    mode: st_k.FFTAxisMode,
) -> None:
    partner = partner_mode_index(mode.k, mode.n)
    assert 0 <= partner < mode.n
    assert partner_mode_index(partner, mode.n) == mode.k


@pytest.mark.property
@given(n=st_k.step_counts(minimum=1, maximum=32))
def test_the_zero_and_nyquist_modes_are_their_own_partners(n: int) -> None:
    assert partner_mode_index(0, 2 * n) == 0
    assert partner_mode_index(n, 2 * n) == n


@pytest.mark.property
@given(cell=st_k.grid_indices())
def test_the_global_mode_index_is_the_row_major_flat_index(
    cell: st_k.GridIndex,
) -> None:
    assert global_mode_index(cell.index, cell.shape) == int(
        np.ravel_multi_index(cell.index, cell.shape)
    )


def test_the_mode_indices_of_an_array_are_those_of_each_entry() -> None:
    shape = (6, 5, 4)
    i, j, k = np.indices(shape).astype(np.int64)

    flat = global_mode_index((i, j, k), shape)
    partner = global_mode_index(
        (partner_mode_index(i, 6), partner_mode_index(j, 5), partner_mode_index(k, 4)),
        shape,
    )

    np.testing.assert_array_equal(flat, np.arange(np.prod(shape)).reshape(shape))
    for cell in np.ndindex(*shape):
        expected = global_mode_index(
            tuple(partner_mode_index(c, n) for c, n in zip(cell, shape)), shape
        )
        assert partner[cell] == expected


def test_the_local_frequency_grid_is_numpys_fftfreq_on_the_owned_window() -> None:
    shape = (16, 8, 8)
    window = (slice(0, 8), slice(0, 8), slice(0, 8))

    components, magnitude = local_fftfreq_grid(shape, window)

    full = [np.fft.fftfreq(n, d=1.0 / n) for n in shape]
    np.testing.assert_allclose(
        components[0], np.broadcast_to(full[0][0:8][:, None, None], (8, 8, 8))
    )
    np.testing.assert_allclose(
        components[1], np.broadcast_to(full[1][0:8][None, :, None], (8, 8, 8))
    )
    assert magnitude.shape == (8, 8, 8)


@pytest.mark.parametrize("channels", [None, 3])
def test_a_run_without_decomposition_gets_its_array_back_without_mpi(
    channels: int | None,
) -> None:
    shape = (4, 6)
    full = shape if channels is None else (channels, *shape)
    field = np.arange(np.prod(full), dtype=np.float64).reshape(full)
    window = (slice(0, 4), slice(0, 6))

    brick = redistribute_to_lbm_brick(
        field, window, DomainDecomposition.disabled(global_grid=shape)
    )

    np.testing.assert_array_equal(brick, field)
    assert not np.shares_memory(brick, field)


@pytest.mark.parametrize("channels", [None, 3])
def test_the_inverse_remap_of_a_run_without_decomposition_is_a_copy(
    channels: int | None,
) -> None:
    shape = (4, 6)
    full = shape if channels is None else (channels, *shape)
    brick = np.arange(np.prod(full), dtype=np.float64).reshape(full)
    window = (slice(0, 4), slice(0, 6))

    field = redistribute_from_lbm_brick(
        brick, window, DomainDecomposition.disabled(global_grid=shape)
    )

    np.testing.assert_array_equal(field, brick)
    assert not np.shares_memory(field, brick)


def test_a_single_rank_complex_transform_round_trips() -> None:
    pytest.importorskip("mpi4py_fft")
    from neurde.runtime.distributed.fft import DistributedComplexFFT

    transform = DistributedComplexFFT((16, 16, 16))
    field = transform.new_real_space()
    rng = np.random.RandomState(0)
    field[:] = rng.standard_normal(field.shape) + 1j * rng.standard_normal(field.shape)

    back = transform.backward(transform.forward(field))

    np.testing.assert_allclose(np.asarray(field), np.asarray(back), atol=1e-12)
