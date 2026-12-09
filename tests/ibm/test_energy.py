# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Lagrangian energy sources of continuum IBM (neurde/ibm/energy.py)."""

from __future__ import annotations

import torch
from neurde.ibm.energy import force_work_lagrangian, heat_source_lagrangian
from neurde.ibm.forcing import direct_forcing_lagrangian


def test_force_work_matches_dot_form() -> None:
    """
    ``W = (u_d + u_ib) .

    lambda / 2`` per marker, one scalar channel.
    """
    u_d = torch.zeros(1, 2, 5, dtype=torch.float64)
    u_ib = torch.zeros(1, 2, 5, dtype=torch.float64)
    u_ib[0, 0] = torch.tensor([0.1, 0.2, 0.0, -0.1, 0.05])
    u_ib[0, 1] = torch.tensor([0.0, 0.1, 0.1, 0.0, -0.2])
    rho = torch.ones(1, 1, 5, dtype=torch.float64)
    lam = direct_forcing_lagrangian(u_d, u_ib, rho)

    work = force_work_lagrangian(u_d, u_ib, lam)

    expected = 0.5 * ((u_d + u_ib) * lam).sum(dim=1, keepdim=True)
    assert work.shape == (1, 1, 5)
    torch.testing.assert_close(work, expected)


def test_force_work_of_a_unit_force_between_unit_and_zero_velocity() -> None:
    work = force_work_lagrangian(
        torch.ones(1, 2, 5), torch.zeros(1, 2, 5), torch.ones(1, 2, 5)
    )

    torch.testing.assert_close(work, torch.ones(1, 1, 5))


def test_heat_source_opposes_temperature_error() -> None:
    """A fluid warmer than the wall target is cooled."""
    target = torch.ones(1, 1, 4, dtype=torch.float64)
    fluid = torch.full((1, 1, 4), 1.2, dtype=torch.float64)
    rho = torch.ones(1, 1, 4, dtype=torch.float64)

    heat = heat_source_lagrangian(target, fluid, rho, Cv=2.5)

    assert torch.all(heat < 0.0)


def test_heat_source_scales_with_the_temperature_gap_and_heat_capacity() -> None:
    wall = torch.full((1, 1, 5), 0.3)
    fluid = torch.full((1, 1, 5), 0.2)
    rho = torch.ones(1, 1, 5)

    heat = heat_source_lagrangian(wall, fluid, rho, Cv=1.5, dt=1.0, stiffness=1.0)

    assert heat.shape == (1, 1, 5)
    torch.testing.assert_close(heat, torch.full_like(heat, 0.15))
