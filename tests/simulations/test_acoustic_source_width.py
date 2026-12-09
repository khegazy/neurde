# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The sources of the acoustic cases are resolved by the grid.

A source has the profile ``exp(-ln 2 r^2 / width^2)``. At a width of 0.2 cell the
neighbours of the source cell get 3e-8 of its peak, so the source is a one-cell delta.
A delta has energy at every wavenumber up to the grid scale, BGK at a relaxation time
near 1/2 damps none of it, and the checkerboard wave that results is 15 percent of
the pressure energy of ``acoustic/double_slit``. A width of one cell removes it.
"""

from __future__ import annotations

import pytest
from tests.support.cases import compose_case_cfg

MIN_WIDTH_CELLS = 1.0
"""The narrowest source width, in cells, that leaves the grid-scale wave below 1
percent."""


@pytest.mark.parametrize(
    "case",
    [
        "acoustic/double_slit",
        "acoustic/rotating_dipole",
        "acoustic/at_quadrupole",
        "acoustic/chirp_dipole",
        "acoustic/line_source",
    ],
)
def test_a_source_is_at_least_one_cell_wide(case: str) -> None:
    cfg = compose_case_cfg(case).case
    # The cases are in lattice units: a length is in cells when the resolution is 1.
    assert cfg.discretization.spatial.resolution == 1
    widths = [s.width for s in cfg.physics.forcing_term.sources]

    assert widths
    assert min(widths) >= MIN_WIDTH_CELLS


def test_the_line_source_is_a_uniform_array_across_the_periodic_edge() -> None:
    """
    Fifteen dipoles 20 cells apart fill the periodic axis, so the wave is a plane wave.

    A source does not wrap around the edge, so each one must lie inside the grid with
    its whole profile. One at the edge of the box, or outside it, leaves a gap that
    radiates a wave that is not planar: it was 22 percent of the rms with one element
    at the edge, and 3 percent with the array centered.
    """
    cfg = compose_case_cfg("acoustic/line_source").case
    (n_x, n_y) = cfg.discretization.spatial.grid
    sources = cfg.physics.forcing_term.sources
    ys = sorted(s.position[1] for s in sources)

    assert len(ys) * 20 == n_y
    assert all(s.position[0] == sources[0].position[0] for s in sources)
    assert ys[0] >= 3 * sources[0].width
    assert ys[-1] <= n_y - 3 * sources[0].width
    gaps = [b - a for a, b in zip(ys, ys[1:])] + [ys[0] + n_y - ys[-1]]
    assert gaps == [20.0] * len(ys)
