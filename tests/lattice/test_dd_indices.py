# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The halo-padded source indices of a stream (`neurde/lattice/dd_indices.py`).

A rank holds ``local_grid`` cells and ``halo_widths`` ghost cells on each side of a sharded
axis. The tables say which padded cell a link reads, for the pull stream and for the
push (plus) stencil.
"""

from __future__ import annotations

import pytest
import torch
from neurde.lattice.dd_indices import build_dd_streaming_source_indices

UNITS = torch.tensor([[-1], [0], [1]])
LOCAL = (4,)
HALO = 1


def _tables(sign: int) -> torch.Tensor:
    _, (table,) = build_dd_streaming_source_indices(
        batch_size=1,
        lattice_units=UNITS,
        device=torch.device("cpu"),
        local_grid=LOCAL,
        halo_widths=[HALO],
        sharded_axes=[0],
        sign=sign,
    )
    return table[0]


@pytest.mark.parametrize("sign", [-1, 1], ids=["pull", "plus"])
def test_a_sharded_axis_reads_the_padded_cell_a_link_points_from_or_to(
    sign: int,
) -> None:
    """The pull stream reads ``i - c`` and the plus stencil ``i + c``, past the halo."""
    cells = torch.arange(LOCAL[0]) + HALO

    table = _tables(sign)

    for q, c in enumerate(UNITS[:, 0].tolist()):
        assert table[q].tolist() == (cells + sign * c).tolist()
