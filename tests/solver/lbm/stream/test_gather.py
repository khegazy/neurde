# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Streaming gather tables (`neurde.solver.lbm.stream.gather` as built by the standard
stream): periodic axes wrap, open axes clamp at the domain edge."""

from __future__ import annotations

import pytest
import torch
from neurde.solver.lbm.stream.gather import flat_pull_index, pull_flat
from tests.support.assertions import present
from tests.support.physics import standard_stream

NX, NY = 16, 8


@pytest.mark.parametrize(
    "periodic",
    [pytest.param([0, 1], id="periodic"), pytest.param([], id="open")],
)
def test_gather_indices_wrap_on_periodic_axes_and_clamp_on_open_ones(
    periodic: list[int],
) -> None:
    stream = standard_stream([0.0, 0.0], periodic=periodic)
    stream.initialize_streaming((NX, NY))
    gather = present(stream.shift_spatial_indices_minus)[0]
    links = stream.lattice.integer_links
    checked = 0
    for q in range(stream.lattice.Q):
        ex = int(links[q, 0])
        if ex > 0:
            expected = (0 - ex) % NX if periodic else 0
            assert torch.all(gather[0, q, 0, :] == expected)
            if not periodic:
                assert not torch.any(gather[0, q, 0, :] == NX - 1)
            checked += 1
        if ex < 0 and not periodic:
            assert torch.all(gather[0, q, -1, :] == NX - 1)
            checked += 1
    assert checked > 0


@pytest.mark.parametrize(
    ("name", "grid"),
    [("D2Q9", (16, 8)), ("D3Q27", (6, 4, 5))],
)
@pytest.mark.parametrize(
    "periodic",
    [pytest.param(None, id="periodic"), pytest.param([], id="open")],
)
def test_a_pull_is_the_population_at_the_cell_each_link_comes_from(
    name: str, grid: tuple[int, ...], periodic: list[int] | None
) -> None:
    """Every link of every cell, of every batch element, takes the population of its own
    channel at the cell its table names; the grid is not square, so an axis taken for
    another is wrong."""
    stream = standard_stream([0.0] * len(grid), periodic=periodic, name=name)
    stream.initialize_streaming(grid)
    batch = 2
    src = torch.rand(batch, stream.lattice.Q, *grid, dtype=torch.float64)
    tables = stream.taps[0].spatial_indices
    want = torch.empty_like(src)
    for b in range(batch):
        for q in range(stream.lattice.Q):
            want[b, q] = src[b, q][tuple(table[0, q] for table in tables)]

    got = stream.weighted_pull(src, stream.taps)

    assert torch.equal(got, want)


def test_a_field_is_pulled_as_the_populations_are() -> None:
    """`pull` hands a quantity of the cells a population leaves the same arrangement
    as the population: each link sees the field at the cell it is pulled from."""
    grid = (16, 8)
    stream = standard_stream([0.0, 0.0], periodic=[], name="D2Q9")
    stream.initialize_streaming(grid)
    field = torch.rand(1, 1, *grid, dtype=torch.float64)
    tables = stream.taps[0].spatial_indices

    got = stream.pull(field)

    for q in range(stream.lattice.Q):
        assert torch.equal(got[0, q], field[0, 0][tuple(t[0, q] for t in tables)])


@pytest.mark.parametrize(
    ("links", "grid", "dtype"),
    [
        pytest.param(9, (800, 800), torch.int32, id="small"),
        pytest.param(27, (1000, 1000, 100), torch.int64, id="beyond-int32"),
    ],
)
def test_a_flat_pull_table_is_as_narrow_as_its_population_allows(
    links: int, grid: tuple[int, ...], dtype: torch.dtype
) -> None:
    """Int32 halves the table until a flattened population has more positions than it
    can address."""
    tables = tuple(
        torch.zeros(1, links, *grid, dtype=torch.int64, device="meta") for _ in grid
    )

    assert flat_pull_index(tables).dtype == dtype


def test_a_pull_through_a_flat_table_needs_the_populations_flat_layout() -> None:
    """`pull_flat` reads the population as ``(B, Q * N)``: position ``q * N + cell``."""
    src = torch.arange(2 * 3 * 4, dtype=torch.float64).reshape(1, 2, 3, 4)
    flat = torch.arange(2 * 12, dtype=torch.int32).flip(0)

    got = pull_flat(src, flat)

    assert torch.equal(got, src.flip(1).flip(2).flip(3))
