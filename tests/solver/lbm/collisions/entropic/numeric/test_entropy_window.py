# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The ELBM entropy root's positivity projection and its Newton iteration, against the
long way round (`tests/support/entropy.py`): every halving tested against the
populations, every iteration read back."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from neurde.solver.lbm.collisions.entropic.numeric.entropy_root import (
    EntropyAlpha,
    entropy_alpha,
    positive_alpha_window,
    project_alpha_positive_populations,
)
from neurde.utils.newton.driver import CHUNK
from tests.support.entropy import reference_entropy_alpha, reference_projection
from torch.utils._python_dispatch import TorchDispatchMode

EPS = torch.finfo(torch.float64).eps
FLOOR = torch.finfo(torch.float64).tiny
Q = 9
WEIGHTS = torch.tensor([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4, dtype=torch.float64)


VELOCITIES = torch.tensor(
    [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, -1], [1, -1], [-1, 1]],
    dtype=torch.float64,
)


def states(
    amplitude: float,
    *,
    seed: int,
    shape: tuple[int, int] = (7, 5),
    conserving: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(f, f_eq)``, ``(2, Q, *shape)``: an equilibrium of random density and a state
    ``amplitude`` away from it (above 1, populations go negative)."""
    generator = torch.Generator().manual_seed(seed)
    density = 0.5 + torch.rand(2, 1, *shape, generator=generator, dtype=torch.float64)
    f_eq = WEIGHTS.view(1, Q, 1, 1) * density
    noise = 2 * torch.rand(2, Q, *shape, generator=generator, dtype=torch.float64) - 1
    if conserving:
        # Mass and momentum of f are those of f_eq: the departure has no component along
        # 1, c_x, c_y under the weight f_eq, which an entropy root needs to exist.
        moments = torch.cat([torch.ones(Q, 1, dtype=torch.float64), VELOCITIES], dim=1)
        weight = f_eq.movedim(1, -1)[..., None]
        gram = (weight[..., None] * moments[:, :, None] * moments[:, None, :]).sum(-3)
        rhs = (weight * moments * noise.movedim(1, -1)[..., None]).sum(-2)
        coefficients = torch.linalg.solve(gram, rhs.unsqueeze(-1)).squeeze(-1)
        noise = noise - torch.einsum("qk,...k->...q", moments, coefficients).movedim(
            -1, 1
        )
    return f_eq * (1 + amplitude * noise), f_eq


@pytest.mark.parametrize("amplitude", [0.05, 0.6, 0.97, 1.6, 4.0])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_projection_is_the_halving_toward_the_reference_tested_against_every_population(
    amplitude: float, seed: int
) -> None:
    """Trials from under the over-relaxation edge to far beyond the positivity limit,
    from a reference that is itself out of the domain where a population is negative,
    give the alpha and the projected mask of testing each halving against the
    populations."""
    f, f_eq = states(amplitude, seed=seed)
    generator = torch.Generator().manual_seed(100 + seed)
    shape = (2, 1, *f.shape[2:])
    proposal = 0.5 + 6.0 * torch.rand(shape, generator=generator, dtype=torch.float64)
    reference = 1.1 + 1.4 * torch.rand(shape, generator=generator, dtype=torch.float64)

    alpha, projected = project_alpha_positive_populations(
        f, f_eq, proposal, alpha_ref=reference, floor=FLOOR
    )

    want, want_projected = reference_projection(
        f, f_eq, proposal, alpha_ref=reference, floor=FLOOR
    )
    assert torch.equal(alpha, want)
    assert torch.equal(projected, want_projected)
    assert bool(projected.any()) == (amplitude > 0.5), "the cases do not reach the edge"


def test_a_negative_population_that_is_rising_needs_alpha_beyond_a_lower_edge() -> None:
    """A cell the model has given up on (a population negative in ``f`` and in
    ``f_eq``, the latter less so) is admissible only above ``alpha = 2``, where the
    mirror rises out of the slack: the window has a lower edge there, which a state of
    positive equilibrium never reaches."""
    f = torch.full((1, Q, 1, 1), 0.2, dtype=torch.float64)
    f_eq = f.clone()
    f[:, 0] = -1.0
    f_eq[:, 0] = -0.5
    proposal = torch.full((1, 1, 1, 1), 1.2, dtype=torch.float64)
    reference = torch.full((1, 1, 1, 1), 2.5, dtype=torch.float64)

    alpha, projected = project_alpha_positive_populations(
        f, f_eq, proposal, alpha_ref=reference, floor=FLOOR
    )

    want, want_projected = reference_projection(
        f, f_eq, proposal, alpha_ref=reference, floor=FLOOR
    )
    assert torch.equal(alpha, want) and torch.equal(projected, want_projected)
    assert float(alpha) > 2.0 and bool(projected)


def test_a_population_that_does_not_move_and_is_negative_blocks_every_alpha() -> None:
    f, f_eq = states(0.3, seed=4)
    f[:, 3, 0, 0] = -1e-3
    f_eq[:, 3, 0, 0] = f[:, 3, 0, 0]

    window = positive_alpha_window(f, f_eq, floor=FLOOR)

    assert bool(window.blocked[:, 0, 0, 0].all())
    assert not bool(window.blocked[:, 0, 1:, :].any())
    assert not bool(window.admits(torch.full_like(window.lo, 2.0))[:, 0, 0, 0].any())


def test_a_cell_with_a_population_that_is_not_finite_goes_back_to_the_reference() -> (
    None
):
    f, f_eq = states(0.3, seed=5)
    f[0, 2, 1, 1] = float("nan")
    shape = (2, 1, *f.shape[2:])
    proposal = torch.full(shape, 1.7, dtype=torch.float64)
    reference = torch.full(shape, 2.0, dtype=torch.float64)

    alpha, projected = project_alpha_positive_populations(
        f, f_eq, proposal, alpha_ref=reference, floor=FLOOR
    )

    assert float(alpha[0, 0, 1, 1]) == 2.0
    assert bool(projected[0, 0, 1, 1])
    assert not bool(projected[1].any())


def test_the_upper_edge_of_the_window_is_where_the_first_population_empties() -> None:
    """Just inside the edge every population of the mirror is nonnegative and just past
    it one is negative; the lower edge of a state whose populations are all positive is
    below zero, which no ``alpha`` of interest reaches."""
    f, f_eq = states(0.9, seed=6)
    window = positive_alpha_window(f, f_eq, floor=FLOOR)
    edge = window.hi
    assert bool(torch.isfinite(edge).all()) and bool((edge > 1.0).all())

    inside = f + (edge * (1.0 - 1e-9)) * (f_eq - f)
    past = f + (edge * (1.0 + 1e-9)) * (f_eq - f)

    assert bool((inside >= 0.0).all())
    assert bool((past.amin(dim=1, keepdim=True) < 0.0).all())
    assert bool((window.lo < 0.0).all())


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("amplitude", [0.02, 0.4, 0.95])
@pytest.mark.parametrize("max_iterations", [1, 3, 20])
@pytest.mark.parametrize("conserving", [False, True])
def test_the_root_is_the_one_found_a_newton_iteration_at_a_time(
    graph: bool, amplitude: float, max_iterations: int, conserving: bool
) -> None:
    """The alpha, which cells converged, how many iterations each took and which were
    projected, whatever the budget (a chunk the budget ends inside included), whether
    the populations are summed one channel at a time or, with a graph recorded,
    whole."""
    f, f_eq = states(amplitude, seed=11, conserving=conserving)
    root = entropy_alpha(
        f.clone().requires_grad_(graph),
        f_eq,
        WEIGHTS,
        s2_series_max=1e-4,
        max_iterations=max_iterations,
        tolerance=EPS**0.5,
        floor=FLOOR,
    )

    alpha, converged, iterations, projected = reference_entropy_alpha(
        f,
        f_eq,
        WEIGHTS,
        s2_series_max=1e-4,
        max_iterations=max_iterations,
        tolerance=EPS**0.5,
        floor=FLOOR,
    )
    assert torch.equal(root.iterations, iterations)
    assert torch.equal(root.converged, converged)
    assert torch.equal(root.projected, projected)
    torch.testing.assert_close(root.alpha, alpha, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    ("amplitude", "max_iterations", "chunks"),
    [(0.0, 20, 0), (0.05, 20, None), (0.95, 3, 2), (0.95, 1, 1)],
)
def test_the_device_is_read_once_per_chunk_of_iterations(
    amplitude: float, max_iterations: int, chunks: int | None
) -> None:
    """Nothing to iterate is no chunk; a budget ends the last chunk early; otherwise the
    iterations run are those of whole chunks up to the one every cell converged in."""
    f, f_eq = states(amplitude, seed=12, conserving=True)
    if amplitude == 0.0:
        f = f_eq.clone()

    root = entropy_alpha(
        f,
        f_eq,
        WEIGHTS,
        s2_series_max=1e-4,
        max_iterations=max_iterations,
        tolerance=EPS**0.5,
        floor=FLOOR,
    )

    most = int(root.iterations.max())
    if chunks is None:
        assert root.iterations_run == -(-most // CHUNK) * CHUNK
        assert bool(root.converged.all())
    elif chunks == 0:
        assert root.iterations_run == 0
    else:
        assert root.iterations_run == max_iterations
        assert most <= max_iterations


def mostly_at_equilibrium(
    *, quiet: float, seed: int, shape: tuple[int, int] = (40, 30)
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(f, f_eq)`` where a fraction *quiet* of the cells is at equilibrium (the series
    root, nothing to iterate) and the others are well away from it."""
    f, f_eq = states(0.6, seed=seed, shape=shape, conserving=True)
    generator = torch.Generator().manual_seed(seed + 100)
    at_rest = torch.rand(2, 1, *shape, generator=generator, dtype=torch.float64) < quiet
    return torch.where(at_rest, f_eq, f), f_eq


class Work(TorchDispatchMode):
    """What a solve costs: the elements of every ``log1p`` its Newton iterations take (the
    populations of the cells they iterate) and the times the device is read."""

    def __init__(self) -> None:
        super().__init__()
        self.logged = 0
        self.reads = 0

    def __torch_dispatch__(  # noqa: ANN204
        self,
        func: Callable[..., torch.Tensor],
        types: object,
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ):
        out = func(*args, **(kwargs or {}))
        if func is torch.ops.aten.log1p.default:
            self.logged += out.numel()
        elif func is torch.ops.aten._local_scalar_dense.default:
            self.reads += 1
        return out


def solved(
    f: torch.Tensor, f_eq: torch.Tensor, *, max_iterations: int, compact_min_cells: int
) -> tuple[Work, EntropyAlpha]:
    with Work() as work:
        root = entropy_alpha(
            f,
            f_eq,
            WEIGHTS,
            s2_series_max=1e-4,
            max_iterations=max_iterations,
            tolerance=EPS**0.5,
            floor=FLOOR,
            compact_min_cells=compact_min_cells,
        )
    return work, root


@pytest.mark.parametrize("max_iterations", [1, 3, 20])
@pytest.mark.parametrize("quiet", [0.0, 0.9])
def test_setting_the_converged_cells_aside_gives_the_root_that_keeps_them(
    max_iterations: int, quiet: float
) -> None:
    """The cells a grid of at least ``compact_min_cells`` does not iterate (the series
    ones, set aside before the first chunk, and the ones that converge) are those the
    solve that keeps them freezes: the root, the iterations each took, which converged and
    which were projected are the same, for less work."""
    f, f_eq = mostly_at_equilibrium(quiet=quiet, seed=5)

    kept_work, kept = solved(
        f, f_eq, max_iterations=max_iterations, compact_min_cells=10**9
    )
    dropped_work, dropped = solved(
        f, f_eq, max_iterations=max_iterations, compact_min_cells=1
    )

    alpha, converged, iterations, projected = reference_entropy_alpha(
        f,
        f_eq,
        WEIGHTS,
        s2_series_max=1e-4,
        max_iterations=max_iterations,
        tolerance=EPS**0.5,
        floor=FLOOR,
    )
    for root in (kept, dropped):
        assert torch.equal(root.iterations, iterations)
        assert torch.equal(root.converged, converged)
        assert torch.equal(root.projected, projected)
        torch.testing.assert_close(root.alpha, alpha, rtol=1e-12, atol=1e-12)
    if quiet:
        assert dropped_work.logged < kept_work.logged


def test_a_graph_being_recorded_keeps_the_layout_of_the_grid_and_every_cell() -> None:
    f, f_eq = mostly_at_equilibrium(quiet=0.9, seed=6)
    f = f.requires_grad_()

    kept_work, _ = solved(f, f_eq, max_iterations=20, compact_min_cells=10**9)
    dropped_work, root = solved(f, f_eq, max_iterations=20, compact_min_cells=1)

    assert dropped_work.logged == kept_work.logged
    assert root.alpha.shape == (2, 1, 40, 30)


@pytest.mark.parametrize("compact_min_cells", [1, 10**9])
def test_a_budget_ends_the_solve_without_a_chunk_of_no_iterations(
    compact_min_cells: int,
) -> None:
    """One read for the series, then one per chunk: a budget of 3 is a chunk of 2 and a
    chunk of 1, and nothing after them."""
    f, f_eq = states(0.95, seed=12, conserving=True)

    work, root = solved(f, f_eq, max_iterations=3, compact_min_cells=compact_min_cells)

    assert not bool(root.converged.all())
    assert root.iterations_run == 3
    assert work.reads == 1 + -(-3 // CHUNK)
