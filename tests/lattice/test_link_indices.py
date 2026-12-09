# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/lattice/link_indices.py`: the cell each link of a cell reaches on a grid."""

from __future__ import annotations

import pytest
import torch
from neurde.lattice.link_indices import shifted_cell_indices

LINKS = torch.tensor([[0, 0], [1, 0], [-1, 0], [0, 1]])


def test_a_cell_reaches_the_cell_a_link_away_in_the_direction_of_the_sign() -> None:
    plus = shifted_cell_indices((3, 3), LINKS, sign=1, periodic_axes=None)
    minus = shifted_cell_indices((3, 3), LINKS, sign=-1, periodic_axes=None)

    assert len(plus) == 2 and plus[0].shape == (1, 4, 3, 3)
    # link 1 is (+1, 0): the plus table of cell (2, 1) wraps to (0, 1), the minus to (1, 1)
    assert (plus[0][0, 1, 2, 1].item(), plus[1][0, 1, 2, 1].item()) == (0, 1)
    assert (minus[0][0, 1, 2, 1].item(), minus[1][0, 1, 2, 1].item()) == (1, 1)
    # link 0 is at rest: a cell reaches itself
    assert (plus[0][0, 0, 2, 1].item(), plus[1][0, 0, 2, 1].item()) == (2, 1)


def test_an_open_axis_does_not_wrap_to_the_opposite_face() -> None:
    plus = shifted_cell_indices((3, 3), LINKS, sign=1, periodic_axes={1})

    # axis 0 is open: the link (+1, 0) of the last row stays on it
    assert plus[0][0, 1, 2, 1].item() == 2
    # axis 1 wraps: the link (0, +1) of the last column reaches the first
    assert plus[1][0, 3, 1, 2].item() == 0


def test_a_cell_whose_links_are_longer_reaches_that_many_links_away() -> None:
    steps = torch.full((1, 1, 5, 5), 2)

    plus = shifted_cell_indices((5, 5), LINKS, sign=1, periodic_axes=None, steps=steps)

    assert plus[0][0, 1, 1, 0].item() == 3


def test_a_velocity_set_of_another_dimension_than_the_grid_is_refused() -> None:
    with pytest.raises(ValueError, match="they must agree"):
        shifted_cell_indices((3,), LINKS, sign=1, periodic_axes=None)
