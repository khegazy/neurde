# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Fixtures shared by the finite-volume forcing tests: the Gauss-Hermite D2Q16 lattice and the
uniform gases at rest the force-source kernels are applied to."""

from __future__ import annotations

import pytest
from neurde.lattice.lattice import Lattice
from tests.support.finite_volume_solver import uniform_gas_cell
from tests.support.forcing_probe import UniformCellState
from tests.support.physics import lattice


@pytest.fixture
def d2q16_lattice() -> Lattice:
    """The finite-volume solver Gauss-Hermite product lattice the Li-Shan sources are written on."""
    return lattice("D2Q16")


@pytest.fixture
def uniform_cell(d2q16_lattice: Lattice) -> UniformCellState:
    """A unit-density gas at rest in equilibrium (``Cv = 1``, ``T = 0.6``)."""
    return uniform_gas_cell(d2q16_lattice, cv=1.0)


@pytest.fixture
def uniform_cell_reference_t(d2q16_lattice: Lattice) -> UniformCellState:
    """``T = theta_ref = 1`` (``Cv = 2.5``): the Li-Shan slice matches ``sum
    xi_i S_i = F`` at ``u = 0``."""
    return uniform_gas_cell(d2q16_lattice, cv=2.5, temperature=1.0)
