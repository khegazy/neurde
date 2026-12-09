# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""TENO with a tanh step in the cells that hold a discontinuity
(`neurde/solver/finite_volume/reconstruction/thinc.py`)."""

from __future__ import annotations

import math

import pytest
import torch
from hypothesis import given
from neurde.solver.finite_volume.reconstruction import build_reconstruction
from neurde.solver.finite_volume.reconstruction.profile import Profile, Step, log_cosh
from neurde.solver.finite_volume.reconstruction.schemes import ThincReconstruction
from neurde.solver.finite_volume.reconstruction.teno import (
    TENO_SHARPNESS,
    teno_cutoff,
    teno_profile,
)
from neurde.solver.finite_volume.reconstruction.thinc import (
    THINC_REACH,
    THINC_STEEPNESS,
    discontinuity_cache,
    discontinuity_field,
    discontinuity_mask,
    thinc_cache,
    thinc_profile,
    thinc_step,
)
from neurde.utils.compile import compile_scope
from tests.support import strategies as st_k
from tests.support.assertions import ATOL, RTOL

POINTS = [5, 6, 8]


def stepped(profile: Profile) -> torch.Tensor:
    """The cells of *profile* that take the tanh step."""
    assert profile.step is not None
    return profile.step.where


def radius(points: int) -> int:
    return points // 2


def jump(points: int, middle: float, at: int = 0) -> list[torch.Tensor]:
    """A step from 0 to 1 with the cell of the window *at* cells from the middle holding
    *middle* (the cells below it 0, above it 1)."""
    r = radius(points)
    return [
        torch.tensor(
            [middle if k == r + at else (0.0 if k < r + at else 1.0)],
            dtype=torch.float64,
        )
        for k in range(2 * r + 1)
    ]


def sine(points: int, shift: float, k: float = 0.3) -> list[torch.Tensor]:
    r = radius(points)
    return [
        torch.tensor([math.sin(k * (j - r) + shift)], dtype=torch.float64)
        for j in range(2 * r + 1)
    ]


def windows(row: torch.Tensor, points: int) -> list[torch.Tensor]:
    """The ``2 (points // 2) + 1`` windows of a row, the ends continued by the end
    cells."""
    r = radius(points)
    padded = torch.cat((row[:1].repeat(r), row, row[-1:].repeat(r)))
    return [padded[k : k + len(row)] for k in range(2 * r + 1)]


def read(row: torch.Tensor, points: int) -> tuple[Profile, torch.Tensor]:
    """The profile of every cell of *row* (open ends) with the cells that hold a
    discontinuity found by the criterion, and those."""
    flags = discontinuity_field(row, 0, periodic=False, points=points, range_dims=(0,))
    return thinc_profile(windows(row, points), flags, points), flags


@pytest.mark.property
@given(
    left=st_k.signed_tensor((8,), bound=10.0),
    gap=st_k.signed_tensor((8,), bound=10.0),
    share=st_k.signed_tensor((8,), bound=1.0),
)
def test_the_step_has_the_cells_average_and_stays_between_the_neighbours(
    left: torch.Tensor, gap: torch.Tensor, share: torch.Tensor
) -> None:
    right = left + gap
    middle = left + gap * (0.5 + 0.45 * share)

    monotone, centre, half_jump, position = thinc_step(
        left, middle, right, THINC_STEEPNESS
    )
    step = Step(monotone, centre, half_jump, position, THINC_STEEPNESS)

    for x in (-0.5, -0.2, 0.0, 0.3, 0.5):
        value = step.at(x)
        low, high = torch.minimum(left, right), torch.maximum(left, right)
        assert bool(((value >= low - ATOL) & (value <= high + ATOL))[monotone].all())
    torch.testing.assert_close(
        step.integral(-0.5, 0.5)[monotone], middle[monotone], rtol=1e-9, atol=1e-9
    )


def test_a_cell_that_is_not_between_its_neighbours_has_no_step() -> None:
    left, middle, right = (
        torch.tensor([v], dtype=torch.float64) for v in (0.0, 2.0, 1.0)
    )

    monotone, *_ = thinc_step(left, middle, right, THINC_STEEPNESS)

    assert not bool(monotone)


def test_the_integral_of_a_step_is_the_integral_of_its_values() -> None:
    step = Step(
        torch.tensor([True]),
        torch.tensor([0.4], dtype=torch.float64),
        torch.tensor([0.7], dtype=torch.float64),
        torch.tensor([0.35], dtype=torch.float64),
        2.3,
    )
    lo, hi = -0.3, 0.45
    nodes = torch.linspace(lo, hi, 20001, dtype=torch.float64)
    values = step.at(nodes.unsqueeze(-1)).squeeze(-1)

    quadrature = torch.trapezoid(values, nodes)

    torch.testing.assert_close(
        step.integral(lo, hi).squeeze().to(torch.float64),
        quadrature,
        rtol=1e-6,
        atol=1e-8,
    )


def test_the_step_of_the_mirrored_profile_is_the_mirror_image() -> None:
    step = Step(
        torch.tensor([True]),
        torch.tensor([0.4], dtype=torch.float64),
        torch.tensor([0.7], dtype=torch.float64),
        torch.tensor([0.35], dtype=torch.float64),
        2.3,
    )

    for x in (-0.5, -0.1, 0.4):
        torch.testing.assert_close(
            step.mirrored().at(x), step.at(-x), rtol=RTOL, atol=ATOL
        )


@pytest.mark.parametrize("z", [0.0, 0.5, -3.0, 40.0, 1e4, -1e4])
def test_log_cosh_is_finite_and_agrees_with_the_definition(z: float) -> None:
    value = log_cosh(torch.tensor([z], dtype=torch.float64))

    assert torch.isfinite(value).all()
    if abs(z) < 40:
        torch.testing.assert_close(
            value,
            torch.log(torch.cosh(torch.tensor([z], dtype=torch.float64))),
            rtol=1e-12,
            atol=1e-14,
        )


@pytest.mark.parametrize("points", POINTS)
@pytest.mark.parametrize("shift", [0.0, 0.7, 1.9])
def test_a_smooth_field_is_flagged_nowhere_and_is_the_teno_profile(
    points: int, shift: float
) -> None:
    x = torch.arange(64, dtype=torch.float64)
    row = torch.sin(0.3 * x + shift)

    profile, flags = read(row, points)

    assert not bool(flags.any())
    assert not bool(stepped(profile).any())
    expected = teno_profile(windows(row, points), points)
    for x in (-0.5, -0.2, 0.3, 0.5):
        torch.testing.assert_close(profile.at(x), expected.at(x), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("points", POINTS)
@pytest.mark.parametrize("middle", [0.3, 0.5, 0.7])
def test_the_cell_that_holds_a_jump_takes_the_step_and_its_neighbours_do_not(
    points: int, middle: float
) -> None:
    row = periodic_step(40, 20, middle)

    profile, flags = read(row, points)

    assert flags.nonzero().flatten().tolist() == [20]
    assert stepped(profile).nonzero().flatten().tolist() == [20]
    torch.testing.assert_close(
        profile.integral(-0.5, 0.5)[20],
        torch.tensor(middle, dtype=torch.float64),
        rtol=1e-9,
        atol=1e-9,
    )
    assert float(profile.at(-0.5)[20]) < middle < float(profile.at(0.5)[20])


@pytest.mark.parametrize("points", POINTS)
def test_a_step_is_sharper_than_the_polynomial_it_replaces(points: int) -> None:
    """The step is the tanh of the neighbours' range, between 0 and 1 and monotone,
    where the TENO profile of the cell is the ENO-like polynomial of the stencil the
    jump does not cross; on a half-filled cell the step is steeper through the
    middle."""
    row = periodic_step(40, 20)

    held, _ = read(row, points)
    plain = teno_profile(windows(row, points), points)

    steep = float(held.at(0.1)[20] - held.at(-0.1)[20])
    assert steep > float(plain.at(0.1)[20] - plain.at(-0.1)[20]) - 1e-12


@pytest.mark.parametrize("points", POINTS)
def test_a_flagged_cell_that_is_an_extremum_is_flat(points: int) -> None:
    """The cell holds a discontinuity but is not between its neighbours: no tanh has its
    average, and the profile is the first-order one."""
    r = radius(points)
    cells = [
        torch.tensor([0.0 if k < r else 1.0], dtype=torch.float64)
        for k in range(2 * r + 1)
    ]
    cells[r] = torch.tensor([-0.4], dtype=torch.float64)

    profile = thinc_profile(cells, torch.tensor([True]), points)

    assert not bool(stepped(profile))
    for x in (-0.5, 0.0, 0.5):
        torch.testing.assert_close(profile.at(x), cells[r], rtol=RTOL, atol=ATOL)


def random_jumps(points: int, n: int) -> list[torch.Tensor]:
    """``n`` windows (columns) of a jump of random height and offset, the middle cell
    holding between a fifth and four fifths of it, with a little noise."""
    generator = torch.Generator().manual_seed(points)
    r = radius(points)
    height = 0.5 + 3.0 * torch.rand(n, generator=generator, dtype=torch.float64)
    offset = torch.randn(n, generator=generator, dtype=torch.float64)
    share = 0.2 + 0.6 * torch.rand(n, generator=generator, dtype=torch.float64)
    noise = 1e-4 * torch.randn(2 * r + 1, n, generator=generator, dtype=torch.float64)
    return [
        offset + height * (share if k == r else float(k > r)) + noise[k]
        for k in range(2 * r + 1)
    ]


@pytest.mark.parametrize("points", POINTS)
def test_the_profile_has_the_average_of_the_cell_where_it_is_stepped_or_not(
    points: int,
) -> None:
    cells = random_jumps(points, 64)
    flag = torch.arange(64) % 2 == 0

    profile = thinc_profile(cells, flag, points)

    torch.testing.assert_close(
        profile.integral(-0.5, 0.5), cells[radius(points)], rtol=1e-8, atol=1e-8
    )
    assert bool(stepped(profile).any())
    assert not bool(stepped(profile)[~flag].any())


def test_the_name_reads_the_cells_of_the_scheme_and_the_criterion_those_around() -> (
    None
):
    for points in POINTS:
        scheme = build_reconstruction(f"teno{points}thinc")
        assert isinstance(scheme, ThincReconstruction)
        assert scheme.radius == points // 2
        assert scheme.detection_radius == points // 2 + THINC_REACH


def test_a_window_of_the_wrong_width_is_refused() -> None:
    with pytest.raises(ValueError, match="reads"):
        thinc_profile([torch.zeros(1)] * 5, torch.tensor([True]), 6)


@pytest.mark.compile
@pytest.mark.parametrize(
    "points", [pytest.param(p, marks=pytest.mark.slow) if p == 8 else p for p in POINTS]
)
def test_the_compiled_profile_matches_the_eager_one_across_a_jump(points: int) -> None:
    cells = random_jumps(points, 30)
    flag = torch.ones(30, dtype=torch.bool)
    thinc_cache.clear()
    eager = thinc_profile(cells, flag, points)

    with compile_scope(True):
        compiled = thinc_profile(cells, flag, points)

    assert len(thinc_cache) == 1
    assert bool(stepped(eager).any())
    for x in (-0.5, -0.2, 0.0, 0.5):
        torch.testing.assert_close(compiled.at(x), eager.at(x), rtol=RTOL, atol=ATOL)


@pytest.mark.slow
@pytest.mark.compile
def test_the_compiled_flags_match_the_eager_ones() -> None:
    generator = torch.Generator().manual_seed(5)
    values = torch.rand(4, 2, 48, generator=generator, dtype=torch.float64).round()
    values[..., 20] = 0.5
    discontinuity_cache.clear()
    eager = discontinuity_field(values, 2, periodic=True, points=6, range_dims=(2,))

    with compile_scope(True):
        compiled = discontinuity_field(
            values, 2, periodic=True, points=6, range_dims=(2,)
        )

    assert len(discontinuity_cache) == 1
    assert bool(eager.any())
    assert torch.equal(compiled, eager)


def periodic_step(n: int, at: int, share: float = 0.5) -> torch.Tensor:
    """A row of *n* cells, zero before cell *at* and one after it, the cell holding
    *share*."""
    row = torch.zeros(n, dtype=torch.float64)
    row[at + 1 :] = 1.0
    row[at] = share
    return row


@pytest.mark.parametrize("points", POINTS)
def test_the_field_flags_the_cell_that_holds_a_jump_and_none_else(points: int) -> None:
    row = periodic_step(40, 20)

    flags = discontinuity_field(row, 0, periodic=False, points=points, range_dims=(0,))

    assert flags.nonzero().flatten().tolist() == [20]


@pytest.mark.parametrize("points", POINTS)
def test_the_field_flags_nothing_in_a_smooth_wave(points: int) -> None:
    x = torch.arange(64, dtype=torch.float64)

    flags = discontinuity_field(
        torch.sin(2 * math.pi * x / 64),
        0,
        periodic=True,
        points=points,
        range_dims=(0,),
    )

    assert not bool(flags.any())


def test_the_field_sees_a_jump_across_the_ends_of_a_periodic_axis_and_not_of_an_open_one() -> (
    None
):
    row = torch.roll(periodic_step(40, 20), 20)  # the cell holding the jump is cell 0

    periodic = discontinuity_field(row, 0, periodic=True, points=6, range_dims=(0,))
    open_axis = discontinuity_field(row, 0, periodic=False, points=6, range_dims=(0,))

    assert periodic.nonzero().flatten().tolist() == [0]
    assert not bool(open_axis.any())


def test_the_field_is_the_per_window_mask_for_every_cell_and_any_axis() -> None:
    generator = torch.Generator().manual_seed(3)
    values = torch.rand(3, 2, 40, generator=generator, dtype=torch.float64).round()
    values[..., 20] = 0.5

    flags = discontinuity_field(
        values, 2, periodic=True, points=6, significance=0.0, range_dims=(2,)
    )

    r = 6 // 2 + THINC_REACH
    padded = torch.cat((values[..., -r:], values, values[..., :r]), dim=-1)
    cells = [padded[..., k : k + 40] for k in range(2 * r + 1)]
    assert torch.equal(
        flags, discontinuity_mask(cells, 6, THINC_REACH, teno_cutoff(6), TENO_SHARPNESS)
    )


@pytest.mark.parametrize("points", POINTS)
def test_a_flagged_cell_takes_the_step_and_an_unflagged_one_is_the_teno_profile(
    points: int,
) -> None:
    r = points // 2
    cells = [
        torch.tensor([0.0 if k < r else 1.0], dtype=torch.float64)
        for k in range(2 * r + 1)
    ]
    cells[r] = torch.tensor([0.3], dtype=torch.float64)

    stepped_profile = thinc_profile(cells, torch.tensor([True]), points)
    plain = thinc_profile(cells, torch.tensor([False]), points)

    assert bool(stepped(stepped_profile))
    torch.testing.assert_close(
        stepped_profile.integral(-0.5, 0.5), cells[r], rtol=1e-9, atol=1e-9
    )
    assert not bool(stepped(plain))
    expected = teno_profile(cells, points)
    for x in (-0.5, 0.1, 0.5):
        torch.testing.assert_close(plain.at(x), expected.at(x), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("points", POINTS)
def test_a_reconstruction_that_is_given_no_flag_is_the_teno_profile(
    points: int,
) -> None:
    scheme = build_reconstruction(f"teno{points}thinc")
    cells = jump(points, 0.3)

    profile = scheme.flagged_profile(cells, None)

    assert profile.step is None
    expected = teno_profile(cells, points)
    for x in (-0.5, 0.1, 0.5):
        torch.testing.assert_close(profile.at(x), expected.at(x), rtol=RTOL, atol=ATOL)


def test_the_noise_of_a_nearly_uniform_field_is_a_discontinuity_unless_it_must_matter() -> (
    None
):
    """The scale separation is relative: a field that is a constant and a little noise has
    cells the criterion flags as it flags a shock. A significance threshold, the share of the
    range of the field the window must span, keeps them out and leaves a real jump."""
    generator = torch.Generator().manual_seed(7)
    noise = 1e-9 * torch.randn(200, generator=generator, dtype=torch.float64)
    field = 1.0 + noise
    field[100:] += 1.0
    field[100] += 0.5

    free = discontinuity_field(
        field, 0, periodic=False, points=6, significance=0.0, range_dims=(0,)
    )
    guarded = discontinuity_field(
        field, 0, periodic=False, points=6, significance=1e-2, range_dims=(0,)
    )

    assert int(free.sum()) > 1
    assert guarded.nonzero().flatten().tolist() == [100]
