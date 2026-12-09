# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""What a case lets a sample be moved by: `neurde/data/augmentation/group.py`."""

from __future__ import annotations

import torch
from neurde.data.augmentation import AllowedOperations
from neurde.lattice.isometry import Isometry


def _draws(
    operations: AllowedOperations, extents: tuple[int, ...], n: int
) -> list[Isometry]:
    generator = torch.Generator().manual_seed(7)
    return [operations.draw(extents, generator) for _ in range(n)]


def test_the_point_group_of_a_square_box_is_drawn_uniformly() -> None:
    """All eight signed permutations of two equal axes turn up about equally often."""
    operations = AllowedOperations(flip=(0, 1), translate=(), exchange=(0, 1))

    counts: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
    for iso in _draws(operations, (4, 4), 4000):
        key = (iso.axes, iso.signs)
        counts[key] = counts.get(key, 0) + 1

    assert len(counts) == 8
    assert all(350 < n < 650 for n in counts.values()), counts


def test_a_draw_moves_only_the_axes_the_case_allows() -> None:
    operations = AllowedOperations(flip=(1,), translate=(0,), exchange=())

    draws = _draws(operations, (5, 7), 200)

    assert all(iso.axes == (0, 1) for iso in draws)
    assert all(iso.signs[0] == 1 for iso in draws)
    assert any(iso.signs[1] == -1 for iso in draws)
    assert all(iso.shifts[1] == 0 and 0 <= iso.shifts[0] < 5 for iso in draws)
    assert {iso.shifts[0] for iso in draws} == set(range(5))


def test_axes_of_different_extent_are_not_exchanged() -> None:
    operations = AllowedOperations(flip=(), translate=(), exchange=(0, 1))

    assert all(iso.axes == (0, 1) for iso in _draws(operations, (4, 5), 100))
    assert {iso.axes for iso in _draws(operations, (4, 4), 100)} == {(0, 1), (1, 0)}
