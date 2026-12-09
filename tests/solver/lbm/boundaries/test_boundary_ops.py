# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Face helpers shared by the domain conditions (`...boundaries.boundary_ops`)."""

from __future__ import annotations

import pytest
from neurde.solver.lbm.boundaries.boundary_ops import outward_normal_sign


@pytest.mark.parametrize(("side", "sign"), [(0, -1.0), (1, 1.0)], ids=["low", "high"])
def test_outward_normal_points_away_from_the_domain(side: int, sign: float) -> None:
    assert outward_normal_sign(side) == sign
