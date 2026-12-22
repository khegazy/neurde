# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define MRTBasis, the moments that an MRT or KBC collision relaxes.

``neurde/solver/lbm/collisions/common/moment_bases.py`` builds them, and the MRT and KBC
configs name one.
"""

from __future__ import annotations

from enum import StrEnum


class MRTBasis(StrEnum):
    """
    The moments that an MRT or KBC collision relaxes.

    ``neurde/solver/lbm/collisions/common/moment_bases.py`` builds them.
    """

    HERMITE = "hermite"
    CENTRAL_HERMITE = "central_hermite"
    ORTHOGONAL = "orthogonal"
