# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the calculator tests."""

from __future__ import annotations

import pytest
from neurde.lattice.lattice import Lattice
from tests.support.physics import lattice


@pytest.fixture(scope="module")
def d2q9() -> Lattice:
    return lattice("D2Q9")
