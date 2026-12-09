# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Warm starts of an iterative equilibrium (`...equilibriums.base_equilibrium`): an initial
condition seeds one named region with multipliers and nothing else.

Initial conditions run before ``forward``, so anything they hand a component is in the
case's frame, not the component's. Multipliers are the one thing that crosses safely:
zeros or a previous run's converged values, neither of which carries a dimension.
"""

from __future__ import annotations

import torch
from neurde.utils.newton.warm_start import BULK
from tests.support.lbm import lbm_solver
from tests.support.solvers import fresh_solver_for


def test_a_seed_lands_in_the_region_it_names() -> None:
    equilibrium = lbm_solver(
        fresh_solver_for("testing/minimal_compressible")
    ).equilibria["G"]
    lambdas = torch.zeros(1, 3, 4, 4)

    equilibrium.seed_warm_start(lambdas, region="inlet")

    assert equilibrium.warm_start("inlet").lambdas is lambdas
    assert equilibrium.warm_start(BULK).lambdas is None
