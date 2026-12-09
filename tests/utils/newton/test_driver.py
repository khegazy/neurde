# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The chunked per-cell Newton loop (`neurde.utils.newton.driver`), on a solve whose cells
need very different numbers of iterations: the square root of ``a``, from 1."""

from __future__ import annotations

import pytest
import torch
from neurde.utils.newton.driver import CHUNK, Cells, run_chunks

TOLERANCE = 1e-12
N = 400


class SquareRoots:
    """Newton on ``x^2 = a`` for every cell, counting the cells each chunk computed."""

    def __init__(self, cells: int = N) -> None:
        self.a = torch.logspace(-6, 6, cells, dtype=torch.float64)
        self.state: Cells = (
            torch.ones(cells, dtype=torch.float64),
            torch.zeros(cells, dtype=torch.bool),
            torch.zeros(cells, dtype=torch.int32),
        )
        self.chunks: list[tuple[int, int]] = []
        """``(cells, iterations)`` of every chunk run."""

    def chunk(
        self, state: Cells, inputs: Cells, single: bool
    ) -> tuple[Cells, torch.Tensor]:
        x, converged, iterations = state
        (a,) = inputs
        n = 1 if single else CHUNK
        self.chunks.append((x.numel(), n))
        for _ in range(n):
            active = ~converged
            x = torch.where(active, 0.5 * (x + a / x), x)
            iterations = iterations + active.to(torch.int32)
            converged = converged | ((x * x - a).abs() <= TOLERANCE * a)
        return (x, converged, iterations), (~converged).sum()

    def settle(
        self,
        state: Cells,
        inputs: Cells,
        unfinished: torch.Tensor,
        single: bool,
        n_active: int,
    ) -> tuple[Cells, int, bool]:
        left = int(unfinished)
        return state, left, left == 0

    def solve(
        self,
        *,
        passes: int = 100,
        unfinished: int | None = None,
        compact_min_cells: int = 10**9,
        compact_fraction: float = 0.5,
    ) -> Cells:
        return run_chunks(
            self.chunk,
            self.settle,
            self.state,
            (self.a,),
            n_cells=self.a.numel(),
            passes=passes,
            active_of=lambda state: ~state[1],
            unfinished=unfinished,
            compact_min_cells=compact_min_cells,
            compact_fraction=compact_fraction,
        )

    @property
    def cell_iterations(self) -> int:
        return sum(cells * n for cells, n in self.chunks)


def test_setting_the_finished_cells_aside_is_less_work_for_the_same_answer() -> None:
    kept, dropped = SquareRoots(), SquareRoots()

    want = kept.solve()
    got = dropped.solve(compact_min_cells=1, compact_fraction=1.0)

    for a, b in zip(want, got, strict=True):
        assert torch.equal(a, b)
    assert bool(got[1].all())
    torch.testing.assert_close(got[0] ** 2, dropped.a, rtol=1e-11, atol=0)
    assert dropped.cell_iterations < kept.cell_iterations
    sizes = [cells for cells, _ in dropped.chunks]
    assert sizes == sorted(sizes, reverse=True)


def test_cells_are_set_aside_only_once_fewer_than_the_fraction_are_left() -> None:
    roots = SquareRoots()

    roots.solve(compact_min_cells=1, compact_fraction=0.5)

    sizes = [cells for cells, _ in roots.chunks]
    assert sizes[0] == N
    assert min(sizes) < N // 2


def test_the_first_chunk_of_a_solve_that_sets_cells_aside_is_one_iteration() -> None:
    big, small = SquareRoots(), SquareRoots()

    big.solve(compact_min_cells=N)
    small.solve(compact_min_cells=N + 1)

    assert big.chunks[0] == (N, 1)
    assert all(n == CHUNK for cells, n in big.chunks if cells < N)
    assert any(cells < N for cells, _ in big.chunks)
    assert all(n == CHUNK for _, n in small.chunks)


def test_a_solve_with_nothing_to_iterate_runs_no_chunk() -> None:
    roots = SquareRoots()

    state = roots.solve(unfinished=0)

    assert roots.chunks == []
    assert all(torch.equal(a, b) for a, b in zip(state, roots.state, strict=True))


def test_cells_known_to_need_nothing_are_set_aside_before_the_first_chunk() -> None:
    roots = SquareRoots()
    x, _, iterations = roots.state
    done = torch.arange(N) % 10 == 0
    roots.state = (torch.where(done, roots.a.sqrt(), x), done, iterations)

    state = roots.solve(
        unfinished=int((~done).sum()), compact_min_cells=1, compact_fraction=1.0
    )

    assert roots.chunks[0][0] == N - N // 10
    assert bool(state[1].all())
    torch.testing.assert_close(state[0] ** 2, roots.a, rtol=1e-11, atol=0)


@pytest.mark.parametrize("passes", [1, 2])
def test_a_solve_runs_no_more_chunks_than_it_is_given_passes(passes: int) -> None:
    roots = SquareRoots()

    state = roots.solve(passes=passes)

    assert len(roots.chunks) == passes
    assert not bool(state[1].all())
