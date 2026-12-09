# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/calculators`: the calculators of a compressible MHD flow that
the dataset records or a model takes as features: the dilatation ``div u`` and the regime
numbers (sonic Mach, Alfvén Mach, plasma beta).

The dilatation is the lattice-stencil divergence, checked against the divergence of a
field whose divergence is known; the regime numbers are pointwise and are checked against
their closed forms on a state whose numbers are round, and through a rollout that records
them.
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.calculators import ChannelDims
from neurde.calculators.macroscopic import Dilatation, MagneticFieldGradients, MhdRegime
from neurde.config.components.calculators import (
    DilatationConfig,
    MagneticFieldGradientsConfig,
    MhdRegimeConfig,
)
from neurde.fields import Fields
from tests.support.solvers import (
    fresh_solver_for,
    rollout_from_observables,
    solver_for,
)

CASE = "testing/minimal_compressible_mhd"
N = 12
GAMMA = 5.0 / 3.0
DIMS = ChannelDims(D=2, Q=9)


def constant(value: float) -> torch.Tensor:
    return torch.full((1, 1, N, N), value, dtype=torch.float64)


def regime_fields(
    density: float, velocity: tuple[float, float], field: tuple[float, float], p: float
) -> Fields:
    return Fields.build(
        catalog=None,
        observables={
            "density": constant(density),
            "velocity": torch.stack([constant(v)[0, 0] for v in velocity])[None],
            "magnetic_field": torch.stack([constant(b)[0, 0] for b in field])[None],
            "pressure": constant(p),
        },
    )


def test_the_regime_numbers_are_the_closed_forms() -> None:
    """``|u| = 1/2``, ``|B|^2 = 1/100``, ``rho = 2``, ``p = 3/10``: ``c_s = 1/2`` so the
    sonic Mach number is 1, ``v_A = sqrt(1/200)`` so the Alfvén Mach number is ``(1/2)
    sqrt(200)``, and ``beta = 2 p / |B|^2 = 60``."""
    solver = solver_for(CASE)
    fields = regime_fields(2.0, (0.3, 0.4), (0.1, 0.0), 0.3)

    out = MhdRegime(MhdRegimeConfig()).compute(fields, solver)

    assert list(out) == ["sonic_mach", "alfven_mach", "plasma_beta"]
    assert GAMMA * 0.3 / 2.0 == pytest.approx(0.25)
    torch.testing.assert_close(out["sonic_mach"], constant(1.0))
    torch.testing.assert_close(out["alfven_mach"], constant(0.5 * math.sqrt(200.0)))
    torch.testing.assert_close(out["plasma_beta"], constant(60.0))


def test_a_cell_with_no_field_has_a_large_alfven_mach_and_beta_and_not_an_infinite_one() -> (
    None
):
    solver = solver_for(CASE)
    fields = regime_fields(1.0, (0.1, 0.0), (0.0, 0.0), 0.3)

    out = MhdRegime(MhdRegimeConfig()).compute(fields, solver)

    for name in ("alfven_mach", "plasma_beta"):
        assert torch.isfinite(out[name]).all()
        assert float(out[name].min()) > 1e6, name


def test_the_regime_numbers_are_one_channel_each() -> None:
    solver = solver_for(CASE)
    calc = MhdRegime(MhdRegimeConfig())

    out = calc.compute(regime_fields(1.0, (0.1, 0.0), (0.1, 0.0), 0.3), solver)

    for output in calc.outputs():
        assert out[output.label].shape == (
            1,
            output.channels(DIMS, featurized=False),
            N,
            N,
        )


def test_the_dilatation_of_a_linear_flow_is_the_sum_of_its_rates_in_the_interior() -> (
    None
):
    """``u = (a x, b y)`` expands at ``a + b`` everywhere the stencil does not wrap the
    periodic box."""
    a, b = 0.02, -0.005
    solver = solver_for(CASE, f"case.discretization.spatial.grid=[{N},{N}]")
    x = torch.arange(N, dtype=torch.float64).view(N, 1).expand(N, N)
    y = torch.arange(N, dtype=torch.float64).view(1, N).expand(N, N)
    fields = Fields.build(
        catalog=None,
        observables={"velocity": torch.stack([a * x, b * y])[None]},
    )

    out = Dilatation(DilatationConfig()).compute(fields, solver)["dilatation"]

    assert out.shape == (1, 1, N, N)
    torch.testing.assert_close(
        out[0, 0, 2:-2, 2:-2],
        torch.full((N - 4, N - 4), a + b, dtype=torch.float64),
        rtol=1e-12,
        atol=1e-14,
    )


def test_the_divergence_and_the_current_of_a_linear_field_are_their_closed_forms() -> (
    None
):
    """``B = (a x + c y, b y)``: ``div B = a + b`` and ``J = dB_y/dx - dB_x/dy = -c``
    in the interior."""
    a, b, c = 0.02, -0.005, 0.01
    solver = solver_for(CASE, f"case.discretization.spatial.grid=[{N},{N}]")
    x = torch.arange(N, dtype=torch.float64).view(N, 1).expand(N, N)
    y = torch.arange(N, dtype=torch.float64).view(1, N).expand(N, N)
    fields = Fields.build(
        catalog=None,
        observables={"magnetic_field": torch.stack([a * x + c * y, b * y])[None]},
    )

    out = MagneticFieldGradients(MagneticFieldGradientsConfig()).compute(fields, solver)

    interior = (0, 0, slice(2, -2), slice(2, -2))
    shape = (N - 4, N - 4)
    torch.testing.assert_close(
        out["divergence_b"][interior],
        torch.full(shape, a + b, dtype=torch.float64),
        rtol=1e-12,
        atol=1e-14,
    )
    torch.testing.assert_close(
        out["current"][interior],
        torch.full(shape, -c, dtype=torch.float64),
        rtol=1e-12,
        atol=1e-14,
    )


def test_a_rollout_records_the_regime_numbers_of_the_state_it_holds() -> None:
    """Asked for under ``output_variables``, the numbers are recorded beside the fields
    they are made of and equal their closed forms on them."""
    solver = fresh_solver_for(
        CASE,
        f"++case.discretization.spatial.grid=[{N},{N}]",
        "++case.physics.output_variables=[mhd_regime, dilatation, mhd_b_gradients]",
    )
    generator = torch.Generator().manual_seed(0)

    def field(low: float, high: float, channels: int = 1) -> torch.Tensor:
        return (
            low + (high - low) * torch.rand(1, channels, N, N, generator=generator)
        ).double()

    state = {
        "density": field(0.8, 1.2),
        "velocity": field(-0.02, 0.02, 2),
        "magnetic_field": field(0.01, 0.04, 2),
        "pressure": field(0.003, 0.005),
    }
    names = [
        "sonic_mach",
        "alfven_mach",
        "plasma_beta",
        "dilatation",
        "current",
        "divergence_b",
    ]

    recorded = rollout_from_observables(
        solver,
        state,
        steps=3,
        record_observables=[
            "density",
            "velocity",
            "magnetic_field",
            "pressure",
            *names,
        ],
    )

    last = {
        name: recorded[name][:, :, -1] for name in recorded if recorded[name].ndim > 2
    }
    speed = last["velocity"].pow(2).sum(dim=1, keepdim=True).sqrt()
    field_norm = last["magnetic_field"].pow(2).sum(dim=1, keepdim=True)
    torch.testing.assert_close(
        last["sonic_mach"],
        speed * last["density"].sqrt() / (GAMMA * last["pressure"]).sqrt(),
    )
    torch.testing.assert_close(
        last["alfven_mach"], speed * last["density"].sqrt() / field_norm.sqrt()
    )
    torch.testing.assert_close(last["plasma_beta"], 2.0 * last["pressure"] / field_norm)
    for name in names[3:]:
        assert torch.isfinite(last[name]).all(), name
        assert float(last[name].abs().max()) > 0.0, name
