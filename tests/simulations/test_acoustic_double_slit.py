# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The geometry of ``acoustic/double_slit``: the wall with two slits that a source in front
of it illuminates.

The test reads the composed case and not a run, because the pattern that a wrong wall
makes (a diffraction that leans to one side) looks plausible in a plot.
"""

from __future__ import annotations

import numpy as np
from tests.support.cases import compose_case_cfg


def test_the_slits_mirror_each_other_about_the_source() -> None:
    case = compose_case_cfg("acoustic/double_slit").case
    nx = case.discretization.spatial.grid[0]
    source_x = case.physics.forcing_term.sources[0].position[0]
    walled = np.zeros(nx, dtype=bool)
    for wall in case.obstacles:
        assert wall.kind == "RigidWall"
        walled[wall.start : wall.end] = True

    # Cell ``i`` has its centre at ``i + 1/2``; its mirror about the source is the cell
    # centred at ``2 source_x - i - 1/2``, and the box is periodic.
    mirror = (np.round(2 * source_x - np.arange(nx) - 1.0).astype(int)) % nx

    assert (~walled).sum() == 32, "two slits of 16 cells"
    np.testing.assert_array_equal(walled, walled[mirror])
