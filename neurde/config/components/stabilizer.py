# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define BGKStabilizerConfig, the config of the stand-in scale of plain BGK.

The collision factory builds it in code for a block with no method
(``neurde.solver.lbm.collisions``). It is not registered: no block selects it.
"""

from __future__ import annotations

from typing import Literal

from neurde.config.collisions.common.base_collision import CollisionConfigBase


class BGKStabilizerConfig(CollisionConfigBase):
    """
    The scale of plain BGK, ``alpha = 2`` in every cell.

    ``dist_label`` names the population whose shape the scale takes.
    """

    # The name of the stand-in. No registry reads it.
    type: Literal["bgk"] = "bgk"
    # The population whose grid the scale takes: the scale is 2 in every cell of it,
    # with one channel.
    dist_label: str = "F"
