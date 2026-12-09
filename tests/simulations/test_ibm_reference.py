# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The Case 3 references of the continuum-IBM experiments
(`simulations/ibm/reference.py`)."""

from __future__ import annotations

import math

import pytest
import torch
from simulations.ibm.reference import drag_coefficient_2d, shock_standoff_over_d

NX, NY = 120, 80
CENTER = (40.0, 40.0)
RADIUS = 5.0


def _uniform_flow(u: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    density = torch.ones(1, 1, NX, NY, dtype=torch.float64)
    velocity = torch.zeros(1, 2, NX, NY, dtype=torch.float64)
    velocity[:, 0] = u
    pressure = torch.full((1, 1, NX, NY), 0.2, dtype=torch.float64)
    return density, velocity, pressure


def test_drag_is_the_streamwise_momentum_the_flow_loses_between_the_box_faces() -> None:
    """A wake that carries ``0.8`` where the stream carried ``1`` through the whole
    downstream face leaves ``(1 - 0.64) H`` of momentum flux per unit depth with the obstacle,
    ``H`` the height of the box (6 D) and ``D = 10``."""
    density, velocity, pressure = _uniform_flow()
    velocity[:, 0, 60:] = 0.8

    cd = drag_coefficient_2d(
        density,
        velocity,
        pressure,
        center=CENTER,
        radius=RADIUS,
        rho_inf=1.0,
        u_inf=1.0,
    )

    height = 2 * 30 + 1  # rows y0..y1 of a box that spans 3 D on each side
    assert cd == pytest.approx((1.0 - 0.64) * height / (0.5 * 10.0))


def test_an_obstacle_that_does_not_change_the_flow_has_no_drag() -> None:
    density, velocity, pressure = _uniform_flow()

    cd = drag_coefficient_2d(
        density,
        velocity,
        pressure,
        center=CENTER,
        radius=RADIUS,
        rho_inf=1.0,
        u_inf=1.0,
    )

    assert cd == pytest.approx(0.0, abs=1e-12)


def test_a_pressure_difference_across_the_box_is_drag() -> None:
    density, velocity, pressure = _uniform_flow()
    pressure[:, :, :45] = 0.5
    pressure[:, :, 45:] = 0.3

    cd = drag_coefficient_2d(
        density,
        velocity,
        pressure,
        center=CENTER,
        radius=RADIUS,
        rho_inf=1.0,
        u_inf=1.0,
    )

    assert cd == pytest.approx((0.5 - 0.3) * 61 / (0.5 * 10.0))


def _profile(shock_at: float, *, width: float, ripple: float) -> torch.Tensor:
    """Density on the centerline: the normal-shock rise over ``width`` cells around
    ``shock_at``, then standing stripes of amplitude ``ripple`` on the plateau."""
    # ρ∞ (γ+1) M² / ((γ-1) M² + 2) at M = 2, γ = 1.4.
    rho_normal = 2.4 * 4.0 / (0.4 * 4.0 + 2.0)
    x = torch.arange(NX, dtype=torch.float64)
    rise = torch.clamp((x - (shock_at - width / 2)) / width, 0.0, 1.0)
    rho = 1.0 + (rho_normal - 1.0) * rise
    stripes = ripple * torch.sin(2 * math.pi * x / 6.0) * (x > shock_at + width)
    density = torch.ones(1, 1, NX, NY, dtype=torch.float64)
    density[0, 0] = (rho + stripes)[:, None]
    return density


def test_the_standoff_is_where_the_density_has_risen_half_way() -> None:
    density = _profile(shock_at=22.0, width=6.0, ripple=0.0)

    standoff = shock_standoff_over_d(
        density,
        center_x=CENTER[0],
        center_y=CENTER[1],
        radius=RADIUS,
        rho_inf=1.0,
        mach=2.0,
        gamma=1.4,
    )

    assert standoff == pytest.approx(
        (CENTER[0] - RADIUS - 22.0) / (2 * RADIUS), abs=0.01
    )


def test_standing_stripes_in_front_of_the_obstacle_do_not_move_the_shock() -> None:
    """The layer between the shock and the obstacle carries stripes whose gradient can
    exceed the shock's; the standoff is the shock's."""
    smooth = _profile(shock_at=22.0, width=8.0, ripple=0.0)
    striped = _profile(shock_at=22.0, width=8.0, ripple=0.4)

    def at(density: torch.Tensor) -> float:
        return shock_standoff_over_d(
            density,
            center_x=CENTER[0],
            center_y=CENTER[1],
            radius=RADIUS,
            rho_inf=1.0,
            mach=2.0,
            gamma=1.4,
        )

    assert at(striped) == pytest.approx(at(smooth))


def test_a_rise_that_starts_behind_the_wall_is_no_shock() -> None:
    density = torch.ones(1, 1, NX, NY, dtype=torch.float64)
    density[:, :, 50:] = 2.6

    standoff = shock_standoff_over_d(
        density,
        center_x=CENTER[0],
        center_y=CENTER[1],
        radius=RADIUS,
        rho_inf=1.0,
        mach=2.0,
        gamma=1.4,
    )

    assert math.isnan(standoff)
