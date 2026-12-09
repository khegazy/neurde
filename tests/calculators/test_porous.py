# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.calculators.porous`: the geometry of a porous medium from its porosity."""

from __future__ import annotations

import torch
from neurde.calculators.porous import Permeability, PorosityGradient
from neurde.config.components.calculators import (
    PermeabilityConfig,
    PorosityGradientConfig,
)
from neurde.fields import Fields
from tests.support.solvers import solver_for

NX, NY = 12, 8
SLOPE = 0.02


def carrier(porosity: torch.Tensor) -> Fields:
    return Fields.build(catalog=None, observables={"porosity": porosity})


def test_the_gradient_of_a_ramp_is_its_slope_away_from_the_edge() -> None:
    solver = solver_for(
        "testing/minimal_weakly", f"case.discretization.spatial.grid=[{NX},{NY}]"
    )
    x = torch.arange(NX, dtype=torch.float64).view(1, 1, NX, 1).expand(1, 1, NX, NY)
    y = torch.arange(NY, dtype=torch.float64).view(1, 1, 1, NY).expand(1, 1, NX, NY)

    along_x = PorosityGradient(PorosityGradientConfig()).evaluate(
        carrier(0.3 + SLOPE * x), solver
    )
    diagonal = PorosityGradient(PorosityGradientConfig()).evaluate(
        carrier(0.3 + SLOPE * x + 2 * SLOPE * y), solver
    )

    interior = (slice(None), slice(None), slice(2, NX - 2), slice(2, NY - 2))
    torch.testing.assert_close(
        along_x[interior], torch.full_like(along_x[interior], SLOPE), rtol=1e-9, atol=0
    )
    torch.testing.assert_close(
        diagonal[interior],
        torch.full_like(diagonal[interior], 5**0.5 * SLOPE),
        rtol=1e-9,
        atol=0,
    )


def test_a_uniform_porosity_has_no_gradient() -> None:
    solver = solver_for(
        "testing/minimal_weakly", f"case.discretization.spatial.grid=[{NX},{NY}]"
    )

    flat = PorosityGradient(PorosityGradientConfig()).evaluate(
        carrier(torch.full((1, 1, NX, NY), 0.77, dtype=torch.float64)), solver
    )

    torch.testing.assert_close(flat, torch.zeros_like(flat), atol=1e-12, rtol=0)


def test_the_permeability_is_the_kozeny_carman_factor_with_the_open_limit_floored() -> (
    None
):
    porosity = torch.tensor([0.0, 0.25, 0.5, 0.9, 1.0], dtype=torch.float64).view(
        1, 1, 5, 1
    )
    cutoff = 0.01

    out = Permeability(PermeabilityConfig(open_cutoff=cutoff)).evaluate(
        carrier(porosity),
        solver=None,  # ty: ignore[invalid-argument-type]
    )

    expected = torch.tensor(
        [0.0, 0.25**3 / 0.75**2, 0.5**3 / 0.5**2, 0.9**3 / 0.1**2, 1.0 / cutoff**2],
        dtype=torch.float64,
    ).view(1, 1, 5, 1)
    torch.testing.assert_close(out, expected)
