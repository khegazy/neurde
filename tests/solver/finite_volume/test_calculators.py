# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The finite-volume solver as a calculator host: the curl, the divergence and the gradient
calculators take its central differences, where the LBM and a surrogate take the lattice
stencil (`neurde.calculators.stencil.SpatialDerivativeHost`).

A field with a known derivative is differenced on the solver's own grid, in the box's
units (the cells are ``grid.spacings`` apart), so a result is the closed form and not a
count of cells.
"""

from __future__ import annotations

import math

import torch
from neurde.calculators.macroscopic import Dilatation, MagneticFieldGradients, Vorticity
from neurde.calculators.porous import PorosityGradient
from neurde.config.components.calculators import (
    DilatationConfig,
    MagneticFieldGradientsConfig,
    PorosityGradientConfig,
    VorticityConfig,
)
from neurde.fields import Fields
from neurde.solver.finite_volume.solver import FiniteVolumeSolver
from neurde.subgrid import sensors
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import (
    fresh_solver_for,
    rollout_from_observables,
    solver_for,
)

UNIFORM = "testing/finite_volume_2d_uniform"
MHD = "testing/minimal_compressible_mhd_finite_volume"
F64 = torch.float64


def solver_of(case: str, n: int) -> FiniteVolumeSolver:
    return finite_volume_solver(
        solver_for(case, f"case.discretization.spatial.grid=[{n},{n}]")
    )


def coordinates(
    solver: FiniteVolumeSolver, n: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The cell coordinates of an ``n x n`` grid, ``(1, 1, n, n)`` along each axis, in
    the box's units."""
    dx, dy = solver.context.grid.spacings
    x = (torch.arange(n, dtype=F64) * dx).view(1, 1, n, 1)
    y = (torch.arange(n, dtype=F64) * dy).view(1, 1, 1, n)
    return x.expand(1, 1, n, n), y.expand(1, 1, n, n)


def carrier(**observables: torch.Tensor) -> Fields:
    return Fields.build(catalog=None, observables=observables)


def test_the_vorticity_of_a_shear_wave_converges_to_its_curl_at_second_order() -> None:
    """``u_y = A sin(k x)`` has curl ``A k cos(k x)``; the central difference of a
    periodic wave has an error that falls by 4 when the cells are halved."""

    def error(n: int) -> float:
        solver = solver_of(UNIFORM, n)
        x, _ = coordinates(solver, n)
        k = 2.0 * math.pi / (n * solver.context.grid.spacings[0])
        velocity = torch.zeros(1, 2, n, n, dtype=F64)
        velocity[:, 1:] = 0.01 * torch.sin(k * x)
        curl = Vorticity(VorticityConfig()).compute(carrier(velocity=velocity), solver)[
            "vorticity"
        ]
        exact = 0.01 * k * torch.cos(k * x)
        return float((curl - exact).abs().max() / exact.abs().max())

    coarse, fine = error(16), error(32)

    assert fine < coarse
    assert math.isclose(coarse / fine, 4.0, rel_tol=0.1)


def test_the_dilatation_of_a_linear_flow_is_the_sum_of_its_rates() -> None:
    """``u = (a x, b y)`` expands at ``a + b`` away from the box's wrapped edge."""
    a, b = 0.02, -0.005
    solver = solver_of(UNIFORM, 16)
    x, y = coordinates(solver, 16)
    velocity = torch.cat([a * x, b * y], dim=1)

    out = Dilatation(DilatationConfig()).compute(carrier(velocity=velocity), solver)

    interior = out["dilatation"][0, 0, 1:-1, 1:-1]
    torch.testing.assert_close(
        interior, torch.full_like(interior, a + b), rtol=1e-12, atol=1e-14
    )


def test_the_divergence_and_the_current_of_a_linear_field_are_their_closed_forms() -> (
    None
):
    """``B = (a x + c y, b y)``: ``div B = a + b`` and ``J = dB_y/dx - dB_x/dy = -c``."""
    a, b, c = 0.02, -0.005, 0.01
    solver = solver_of(MHD, 16)
    x, y = coordinates(solver, 16)
    field = torch.cat([a * x + c * y, b * y], dim=1)

    out = MagneticFieldGradients(MagneticFieldGradientsConfig()).compute(
        carrier(magnetic_field=field), solver
    )

    interior = (0, 0, slice(1, -1), slice(1, -1))
    div, current = out["divergence_b"][interior], out["current"][interior]
    torch.testing.assert_close(div, torch.full_like(div, a + b), rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(
        current, torch.full_like(current, -c), rtol=1e-12, atol=1e-14
    )


def test_the_gradient_of_a_porosity_ramp_is_its_slope() -> None:
    slope = 0.02
    solver = solver_of(UNIFORM, 16)
    x, y = coordinates(solver, 16)
    porosity = 0.3 + slope * x + 2 * slope * y

    out = PorosityGradient(PorosityGradientConfig()).evaluate(
        carrier(porosity=porosity), solver
    )

    interior = out[0, 0, 1:-1, 1:-1]
    torch.testing.assert_close(
        interior, torch.full_like(interior, 5**0.5 * slope), rtol=1e-12, atol=0
    )


def test_a_rollout_records_the_vorticity_and_the_divergence_of_the_state_it_holds() -> (
    None
):
    """Asked for under ``output_variables``, the derived fields of a finite-volume run
    are recorded with the fields they are made of, and equal the central differences of
    them."""
    n = 16
    solver = fresh_solver_for(
        MHD,
        f"++case.discretization.spatial.grid=[{n},{n}]",
        "++case.physics.output_variables=[vorticity, mhd_b_gradients]",
    )
    dx, dy = finite_volume_solver(solver).context.grid.spacings
    generator = torch.Generator().manual_seed(0)

    def field(low: float, high: float, channels: int = 1) -> torch.Tensor:
        return (
            low + (high - low) * torch.rand(1, channels, n, n, generator=generator)
        ).double()

    state = {
        "density": field(0.8, 1.2),
        "velocity": field(-0.02, 0.02, 2),
        "magnetic_field": field(0.01, 0.04, 2),
        "pressure": field(0.003, 0.005),
    }
    state["temperature"] = state["pressure"] / state["density"]
    state["psi"] = torch.zeros_like(state["density"])

    recorded = rollout_from_observables(
        solver,
        state,
        steps=3,
        record_observables=["velocity", "magnetic_field", "vorticity", "divergence_b"],
    )
    recorded = {
        name: recorded[name][:, :, -1]
        for name in ("velocity", "magnetic_field", "vorticity", "divergence_b")
    }

    def d(f: torch.Tensor, axis: int, h: float) -> torch.Tensor:
        return (f.roll(-1, dims=axis) - f.roll(1, dims=axis)) / (2.0 * h)

    u = recorded["velocity"]
    b = recorded["magnetic_field"]
    torch.testing.assert_close(
        recorded["vorticity"],
        d(u[:, 1:], 2, dx) - d(u[:, :1], 3, dy),
    )
    torch.testing.assert_close(
        recorded["divergence_b"],
        d(b[:, :1], 2, dx) + d(b[:, 1:], 3, dy),
    )


def test_the_shock_sensors_are_the_calculators_of_the_finite_volume_solver() -> None:
    """The dilatation and the enstrophy a sensor switches on are the divergence of the
    velocity and the squared curl of it that the calculators record: one central
    difference over the same cells."""
    solver = solver_of(UNIFORM, 12)
    torch.manual_seed(0)
    velocity = torch.randn(1, 2, 12, 12, dtype=F64)
    fields = carrier(velocity=velocity)
    spacings = solver.context.grid.spacings

    dilatation = Dilatation(DilatationConfig()).compute(fields, solver)["dilatation"]
    vorticity = Vorticity(VorticityConfig()).compute(fields, solver)["vorticity"]

    torch.testing.assert_close(
        sensors.dilatation(velocity, spacings, solver.periodic), dilatation
    )
    torch.testing.assert_close(
        sensors.enstrophy(velocity, spacings, solver.periodic), vorticity.square()
    )
