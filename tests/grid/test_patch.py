# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""A patch of a coarse level (`neurde/grid/patch.py`)."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from neurde.config.components.refinement import PatchConfig
from neurde.grid.patch import Patch


def test_a_patch_is_padded_on_every_side_but_the_axes_it_spans() -> None:
    box = Patch(lo=(4, 4), hi=(8, 10), ratio=2, ghost=2)
    slab = Patch(lo=(4, 0), hi=(8, 10), ratio=2, ghost=2, through=(1,))

    assert box.shape == (12, 16)
    assert slab.shape == (12, 20)
    assert (slab.ghost_cells(0), slab.ghost_cells(1)) == (2, 0)
    assert slab.interior == (8, 20)
    assert slab.inside == (slice(2, 10), slice(0, 20))
    assert slab.covered == (slice(4, 8), slice(0, 10))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"ratio": 1}, "at least 2"),
        ({"ghost": 3}, "whole coarse cells"),
        ({"hi": (4, 6)}, "is empty"),
        ({"through": (2,)}, "distinct axes"),
        ({"through": (1, 1)}, "distinct axes"),
    ],
)
def test_a_patch_that_cannot_exist_is_refused(
    kwargs: dict[str, Any], message: str
) -> None:
    arguments: dict[str, Any] = {
        "lo": (4, 4),
        "hi": (8, 8),
        "ratio": 2,
        "ghost": 2,
        **kwargs,
    }

    with pytest.raises(ValueError, match=message):
        Patch(**arguments)


def test_the_composite_integral_weighs_each_cell_by_its_volume() -> None:
    """The coarse cells the box does not cover and the fine cells of the box, each by
    the volume of its cell."""
    patch = Patch(lo=(2, 0), hi=(4, 6), ratio=2, ghost=2, through=(1,))
    coarse = torch.ones(1, 1, 8, 6)
    fine = torch.ones(1, 1, *patch.shape)

    total = patch.composite_integral(coarse, fine, coarse_dx=1.0, fine_dx=0.5)

    assert float(total) == pytest.approx(8 * 6)


def test_a_patch_of_a_case_spans_the_periodic_axes_it_covers_in_full() -> None:
    box = PatchConfig(lo=[4, 4], hi=[8, 10], ratio=2)
    slab = PatchConfig(lo=[4, 0], hi=[8, 16], ratio=2)
    everything = PatchConfig(lo=[0, 0], hi=[16, 16], ratio=2)
    periodic = frozenset({0, 1})

    assert Patch.of(box, counts=(16, 16), periodic_axes=periodic, ghost=2) == Patch(
        lo=(4, 4), hi=(8, 10), ratio=2, ghost=2
    )
    assert Patch.of(slab, counts=(16, 16), periodic_axes=periodic, ghost=2).through == (
        1,
    )
    assert Patch.of(
        everything, counts=(16, 16), periodic_axes=periodic, ghost=2
    ).through == (0, 1)


@pytest.mark.parametrize(
    ("config", "counts", "periodic", "message"),
    [
        # a box that reaches the end of an axis the coarse level does not wrap
        (PatchConfig(lo=[4, 0], hi=[8, 16], ratio=2), (16, 16), {0}, "does not wrap"),
        # a box past the domain
        (PatchConfig(lo=[4, 4], hi=[8, 20], ratio=2), (16, 16), {0, 1}, "beyond"),
        # a box of another dimension
        (PatchConfig(lo=[4], hi=[8], ratio=2), (16, 16), {0, 1}, "dimensions"),
    ],
)
def test_a_box_the_domain_cannot_hold_is_refused(
    config: PatchConfig, counts: tuple[int, ...], periodic: set[int], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        Patch.of(config, counts=counts, periodic_axes=frozenset(periodic), ghost=2)
