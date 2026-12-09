# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The interpolation kernel of a shifted lattice, on a real solver.

A lattice shift is a gauge of the discretization: the same smooth problem on a lattice
shifted by ``(s, 0)`` and on the unshifted one has the same solution, and what separates
them is the error of interpolating the populations onto the shifted lattice every step.
A linear kernel leaves a measurable error; a cubic one removes most of it.
"""

from __future__ import annotations

import torch
from tests.support.cases import compose_case
from tests.support.solvers import build_solver, rollout_from_case_initialize

CASE = "testing/minimal_compressible"
STEPS = 60


def _density(*overrides: str) -> torch.Tensor:
    run_cfg = compose_case(
        CASE, ["case.discretization.spatial.grid=[64,64]", *overrides]
    )
    solver, discretization = build_solver(run_cfg)
    _, observables = rollout_from_case_initialize(
        solver, run_cfg, discretization, steps=STEPS
    )
    return observables["density"]


def test_a_cubic_lattice_shift_tracks_the_unshifted_lattice_better_than_a_linear_one() -> (
    None
):
    """
    A Gaussian density pulse (amplitude 0.05, ``sigma = 6`` cells) for 60 steps on a
    lattice shifted by 0.15 cells.

    Against the unshifted lattice the linear kernel is off by 2.9% of the pulse and the
    cubic Lagrange and cubic spline kernels by 0.23% and 0.24%: the rest is the shifted
    equilibrium, which no kernel changes.
    """
    unshifted = _density("case.lattice.shifts=[0.0,0.0]")
    pulse = float((unshifted - unshifted.mean()).abs().max())

    def error(family: str, degree: int) -> float:
        density = _density(
            "case.lattice.shifts=[0.15,0.0]",
            f"solver.interpolation.family={family}",
            f"solver.interpolation.degree={degree}",
        )
        return float((density - unshifted).abs().max()) / pulse

    linear = error("lagrange", 1)

    assert error("lagrange", 3) < linear / 3
    assert error("bspline", 3) < linear / 3
