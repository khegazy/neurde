# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The robust statistics of a pre-pass (`neurde/normalization/robust.py`): a median and a
median absolute deviation of cells sampled from a few batches."""

from __future__ import annotations

import pytest
import torch
from neurde.normalization.robust import (
    FALLBACK_QUANTILE,
    Reservoir,
    robust_center_scale,
    robust_scale,
)

DTYPE = torch.float64


def gaussian(shape: tuple[int, ...], *, seed: int = 0) -> torch.Tensor:
    return torch.randn(
        shape, generator=torch.Generator().manual_seed(seed), dtype=DTYPE
    )


def test_the_median_and_deviation_of_a_gaussian_are_its_location_and_0_6745_sigma() -> (
    None
):
    """``MAD = 0.6745 sigma`` for a normal distribution: the constant that makes the
    statistic comparable to a standard deviation."""
    cells = 3.0 + 0.25 * gaussian((2, 400_000))

    center, scale, fallback = robust_center_scale(cells)

    torch.testing.assert_close(
        center, torch.full((2,), 3.0, dtype=DTYPE), atol=2e-3, rtol=0
    )
    torch.testing.assert_close(
        scale, torch.full((2,), 0.25 * 0.6745, dtype=DTYPE), rtol=1e-2, atol=0
    )
    assert not fallback.any()


def test_a_tail_of_spikes_does_not_move_the_statistics_a_standard_deviation_would_follow() -> (
    None
):
    """What the mean and standard deviation of a sparse nonequilibrium feature are: the
    spikes. One cell in a hundred at a thousand scales leaves the median and the deviation
    where the bulk puts them."""
    bulk = 1e-6 * gaussian((1, 100_000))
    spiked = bulk.clone()
    spiked[0, ::100] = 1e-3

    _, clean, _ = robust_center_scale(bulk)
    center, robust, _ = robust_center_scale(spiked)

    torch.testing.assert_close(robust, clean, rtol=2e-2, atol=0)
    assert abs(float(center)) < 0.05 * float(robust)
    assert float(spiked.std()) > 50 * float(robust)


def test_a_channel_that_is_its_median_in_most_cells_falls_back_to_a_quantile() -> None:
    """More than half of the cells exactly on the centre makes the median deviation
    zero, and nothing to divide by: the 0.9 quantile of the deviations stands in."""
    cells = torch.zeros(1, 1000, dtype=DTYPE)
    cells[0, :200] = torch.linspace(1.0, 2.0, 200, dtype=DTYPE)

    center, scale, fallback = robust_center_scale(cells)

    assert float(center) == 0.0
    assert bool(fallback)
    expected = torch.nanquantile(cells.abs(), FALLBACK_QUANTILE, dim=1)
    torch.testing.assert_close(scale, expected)
    assert float(scale) > 0.0


def test_a_constant_channel_has_a_scale_of_one_not_zero() -> None:
    center, scale, _ = robust_center_scale(torch.full((1, 500), 0.3, dtype=DTYPE))

    assert float(center) == pytest.approx(0.3)
    assert float(scale) == 1.0


def test_cells_that_are_not_finite_are_not_cells() -> None:
    cells = 0.5 * gaussian((1, 50_000))
    clean_center, clean_scale, _ = robust_center_scale(cells)
    cells[0, ::7] = torch.nan
    cells[0, 1::11] = torch.inf

    center, scale, _ = robust_center_scale(cells)

    torch.testing.assert_close(center, clean_center, atol=1e-2, rtol=0)
    torch.testing.assert_close(scale, clean_scale, rtol=2e-2, atol=0)


def test_a_robust_scale_of_deviations_is_their_median() -> None:
    deviation = torch.tensor([[1.0, 2.0, 3.0, 4.0, 100.0]], dtype=DTYPE)

    scale, fallback = robust_scale(deviation)

    assert float(scale) == 3.0
    assert not bool(fallback)


def test_a_reservoir_keeps_a_fixed_number_of_cells_per_batch_whatever_the_grid() -> (
    None
):
    reservoir = Reservoir(cells_per_batch=64)
    reservoir.add(gaussian((2, 3, 20, 20)))
    reservoir.add(gaussian((5, 3, 4, 4), seed=1))

    cells = reservoir.collect()

    assert cells.shape == (3, 128)
    # The second batch has 80 cells a channel and keeps 64; a batch with fewer than the
    # quota is padded with nan, which no statistic reads.
    small = Reservoir(cells_per_batch=64)
    small.add(gaussian((1, 3, 4, 4)))
    padded = small.collect()
    assert padded.shape == (3, 64)
    assert int(torch.isnan(padded).sum(dim=1)[0]) == 64 - 16


def test_the_cells_of_one_batch_are_the_same_cells_in_every_channel() -> None:
    """Cell ``i`` of channel 0 and of channel 1 are the same grid point: a statistic
    that couples channels reads rows, not independent draws."""
    values = torch.arange(2 * 30, dtype=DTYPE).reshape(1, 2, 30)
    reservoir = Reservoir(cells_per_batch=10)
    reservoir.add(values)

    cells = reservoir.collect()

    torch.testing.assert_close(
        cells[1] - cells[0], torch.full((10,), 30.0, dtype=DTYPE)
    )


def test_collecting_from_a_reservoir_that_saw_nothing_is_an_error() -> None:
    with pytest.raises(ValueError, match="saw no batch"):
        Reservoir(cells_per_batch=8).collect()
