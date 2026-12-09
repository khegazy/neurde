# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Bed topography in the shifted-equilibrium shallow-water model.

The bed enters as the force ``F_b = -g h ∇z_b`` ([@Hosseini2025, Eqs. 5-6]; ``h`` is the depth over
the bed). Still water over it, ``h + z_b = const``, is a steady state of the equations;
the discrete one is only second-order balanced, which is what
[@Hosseini2025, Sec. III.B.1] shows for both reference pressures, and what is held
here.
"""

from __future__ import annotations

import pytest
import torch
from tests.physics_schemes.shallow_water.test_shifted_physics import (
    NY,
    VISCOSITY,
    column,
    wavenumber,
)
from tests.support.solvers import fresh_solver_for, rollout_from_observables


def lake_at_rest_drift(split: str, nx: int) -> tuple[float, float]:
    """The largest speed and the largest change in depth of still water over a bed."""
    bed = (0.05 * (1.0 - torch.cos(wavenumber(nx) * column(nx)))).expand(1, 1, nx, NY)
    bed = bed.clone()
    height = 1.0 - bed
    velocity = torch.zeros(1, 2, nx, NY, dtype=torch.float64)
    steps = 600
    solver = fresh_solver_for(
        "testing/minimal_swe",
        f"case.discretization.spatial.grid=[{nx},{NY}]",
        f"case.discretization.temporal.grid={steps}",
        "case.physics.parameters.gravity=0.04",
        "~case.physics.parameters.reynolds",
        f"+case.physics.parameters.kinematic_viscosity={VISCOSITY[split]}",
        f"+case.physics.parameters.pressure_split={split}",
        "io.save_every_n=1",
    )

    results = rollout_from_observables(
        solver,
        {"height": height, "velocity": velocity, "bed_height": bed},
        steps=steps,
    )

    return (
        float(results["velocity"].abs().max()),
        float((results["height"][0, 0] - height[0, 0]).abs().max()),
    )


@pytest.mark.parametrize("split", ["lattice", "hydrostatic"])
def test_still_water_over_a_bed_is_second_order_balanced(split: str) -> None:
    """Doubling the resolution cuts the spurious speed and the drift in depth by ~4."""
    coarse_speed, coarse_depth = lake_at_rest_drift(split, 64)
    fine_speed, fine_depth = lake_at_rest_drift(split, 128)

    assert coarse_speed / fine_speed > 3.3
    assert coarse_depth / fine_depth > 3.3
    assert fine_depth < 1e-3
