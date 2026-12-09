# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The Anderson mixer (``neurde/utils/anderson.py``) on affine fixed-point problems.

The problems are the ones that the consistent initial populations meet: one geometric mode
with a ratio near -1 (the stiff limit of the collision), and several modes with ratios
near +1 (a viscous flow, where each node shifts a mode by its own phase). The plain
iteration needs hundreds of steps on the second kind and stalls on the first.
"""

from __future__ import annotations

import pytest
import torch
from neurde.utils.anderson import AndersonMixer, inner


def affine(ratios: list[float], size: int = 6):
    """The map ``x -> diag(ratios) x + b`` on a state of two tensors, and its fixed
    point."""
    generator = torch.Generator().manual_seed(3)
    target = torch.randn(
        2, len(ratios) * size, generator=generator, dtype=torch.float64
    )
    scale = torch.tensor(ratios, dtype=torch.float64).repeat_interleave(size)

    def image(state: list[torch.Tensor]) -> list[torch.Tensor]:
        return [x * scale + (1.0 - scale) * a for x, a in zip(state, target)]

    return image, [a for a in target]


def iterate(image, start, mixer: AndersonMixer | None, tolerance: float, limit: int):
    state, steps = start, 0
    while steps < limit:
        steps += 1
        out = image(state)
        error = max(float((g - x).abs().amax()) for x, g in zip(state, out))
        if error <= tolerance:
            return out, steps
        state = out if mixer is None else mixer.next(state, out)
    return state, steps


def test_a_mode_of_ratio_near_minus_one_converges_in_two_steps_where_picard_stalls() -> (
    None
):
    image, fixed = affine([-0.999])
    start = [torch.zeros_like(a) for a in fixed]

    _, picard = iterate(image, start, None, 1e-9, 200)
    out, mixed = iterate(image, start, AndersonMixer(2), 1e-9, 200)

    assert picard == 200
    assert mixed <= 3
    for got, want in zip(out, fixed):
        torch.testing.assert_close(got, want, rtol=0.0, atol=1e-8)


def test_modes_near_one_need_as_many_differences_as_there_are_modes() -> None:
    ratios = [0.999, 0.99, 0.97, 0.9, 0.5]
    image, fixed = affine(ratios)
    start = [torch.zeros_like(a) for a in fixed]

    _, picard = iterate(image, start, None, 1e-9, 2000)
    _, shallow = iterate(image, start, AndersonMixer(2), 1e-9, 2000)
    out, deep = iterate(image, start, AndersonMixer(len(ratios)), 1e-9, 2000)

    assert picard == 2000
    assert deep <= 2 * len(ratios)
    assert shallow > 10 * deep
    for got, want in zip(out, fixed):
        # The distance to the fixed point is the residual over ``1 - 0.999``.
        torch.testing.assert_close(got, want, rtol=0.0, atol=1e-5)


def test_the_mixer_keeps_at_most_depth_differences() -> None:
    image, fixed = affine([0.99, 0.9])
    mixer = AndersonMixer(3)

    iterate(image, [torch.zeros_like(a) for a in fixed], mixer, 1e-14, 40)

    assert len(mixer.d_res) == len(mixer.d_img) == 3


def test_the_first_call_is_the_plain_iteration() -> None:
    state = [torch.zeros(4)]
    image = [torch.ones(4)]

    out = AndersonMixer(2).next(state, image)

    torch.testing.assert_close(out[0], image[0])
    assert out[0] is not image[0]


def test_a_float32_state_does_not_lose_its_small_residuals() -> None:
    image, fixed = affine([0.9, 0.5])
    start = [torch.zeros_like(a).float() for a in fixed]

    def image32(state: list[torch.Tensor]) -> list[torch.Tensor]:
        return [g.float() for g in image([x.double() for x in state])]

    out, steps = iterate(image32, start, AndersonMixer(3), 1e-6, 50)

    assert steps < 50
    assert out[0].dtype == torch.float32


def test_the_inner_product_sums_in_float64() -> None:
    big = [torch.full((1000,), 1e-4, dtype=torch.float32)]

    assert inner(big, big) == pytest.approx(1000 * 1e-8, rel=1e-5)


def test_a_depth_below_one_is_refused() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        AndersonMixer(0)
