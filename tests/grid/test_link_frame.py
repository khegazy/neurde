# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/context/link_frame.py`: the length of each cell's links, in lattice links.

The frame of a run on the lattice's own links is the identity, so a kernel converts
without asking whether there is a medium; a frame with a scale divides a velocity or a
force by it on the way into the unit-link kernels and multiplies the momentum they sum
on the way out. (What the stream makes of the scale is
`tests/solver/lbm/stream/test_link_geometry.py`.)
"""

from __future__ import annotations

import torch
from neurde.grid.link_frame import UNIT_LINKS, LinkFrame

SCALE = torch.tensor([[[[1.0, 1.5], [2.0, 2.7]]]], dtype=torch.float64)


def test_the_lattices_own_links_convert_nothing() -> None:
    values = torch.rand(1, 2, 2, 2, dtype=torch.float64)

    assert UNIT_LINKS.in_unit_links(values) is values
    assert UNIT_LINKS.on_physical_links(values) is values
    assert UNIT_LINKS.has_unit_links
    assert UNIT_LINKS.has_whole_links


def test_a_scale_converts_into_the_unit_links_and_back_cell_by_cell() -> None:
    frame = LinkFrame(SCALE)
    velocity = torch.rand(1, 2, 2, 2, dtype=torch.float64)

    torch.testing.assert_close(frame.in_unit_links(velocity), velocity / SCALE)
    torch.testing.assert_close(
        frame.on_physical_links(frame.in_unit_links(velocity)), velocity
    )


def test_the_frame_knows_whether_every_cell_is_on_the_lattices_links() -> None:
    assert LinkFrame(torch.ones(1, 1, 3, 3, dtype=torch.float64)).has_unit_links
    assert not LinkFrame(SCALE).has_unit_links
    assert not LinkFrame(SCALE).has_whole_links


def test_a_scale_a_rounding_from_a_whole_number_is_whole() -> None:
    """An authored ``2`` arrives as a ratio of speeds a ulp from it."""
    rounded = torch.full((1, 1, 2, 2), 2.0000000000000004, dtype=torch.float64)

    assert LinkFrame(rounded).has_whole_links
