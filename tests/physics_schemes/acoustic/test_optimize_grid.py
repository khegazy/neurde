# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/physics_schemes/acoustic/optimize_grid.py`: what the acoustic grid optimizer
asks for."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from neurde.config.common.discretization import OptimalDerivationConfig
from neurde.physics_schemes.registry import get_grid_optimizer
from neurde.runtime.optimize_grid import OptimalGridPlan
from neurde.units.flow_reference import FlowReference
from tests.support.optimal_grid import (
    compose_after_optimal_derived,
    derive_optimal_grid_file,
    resolved_grid,
)


def test_acoustic_missing_viscosity_is_reported() -> None:
    """With the sound speed and wavelength stated, the viscosity is still asked for."""
    missing = get_grid_optimizer("acoustic").missing_inputs(
        parameters={},
        reference=FlowReference(),
        optimal_cfg=OptimalDerivationConfig(feature_length=0.1, sound_speed=340.0),
        domain_length=(1.0, 1.0),
    )

    assert missing == ["kinematic_viscosity"]


XIA_SOUND_SPEED = 2000.0 / math.sqrt(3.0)
"""The lattice's own sound speed at 1 m and 0.5 ms [@Xia2022, Table 1]."""
XIA_WAVELENGTH = XIA_SOUND_SPEED / 25.0
"""The wavelength of the case's 25 Hz Ricker wavelet, 46.19 m."""
THETA_0 = 1.0 / 3.0
"""The D2Q9 lattice reference temperature, written out."""


def derive_xia(tmp_path: Path, *overrides: str, optimal: str = "") -> OptimalGridPlan:
    """The Xia case's grid derived at 46 points per wavelength, its spatial axis
    replaced by *overrides* and *optimal* added to its ``optimal`` block."""
    plan, _ = derive_optimal_grid_file(
        "acoustic/xia-homogeneous",
        tmp_path,
        extra_overrides=[
            "~case.discretization.spatial",
            "~case.discretization.temporal.resolution",
            "+case.discretization.optimal={"
            f"feature_length: {XIA_WAVELENGTH!r}, sound_speed: {XIA_SOUND_SPEED!r}, "
            f"points_per_feature: 46{optimal}}}",
            # The derived grid has no cell to place the source by yet: where it stands is a
            # length (the middle of the case's 801 cells of 1 m, 400.5 m from the corner).
            "~case.physics.forcing_term.sources.0.position",
            "+case.physics.forcing_term.sources.0.position=[400.5,400.5]",
            *overrides,
        ],
    )
    return plan


def test_a_derived_grid_spans_the_domain_its_discretization_states(
    tmp_path: Path,
) -> None:
    """
    The domain is geometry, stated as ``discretization.spatial.length``.

    At 46 points per
    wavelength the cell is at most ``lambda / 46``; 320 m along the first axis is
    ``ceil(320 / (lambda / 46)) = 319`` cells of ``320 / 319`` m, and 150 m along the second
    the nearest whole number of those, 150. The step is ``dx sqrt(theta_0) / c`` and
    ``tau = 1/2 + (nu dt / dx^2) / theta_0``. Before, the domain was ``reference.length``,
    one case unit unless stated: a single cell of 1 m.
    """
    plan = derive_xia(tmp_path, "+case.discretization.spatial={length: [320.0, 150.0]}")
    cells = math.ceil(320.0 / (XIA_WAVELENGTH / 46))
    dx = 320.0 / cells
    dt = dx * math.sqrt(THETA_0) / XIA_SOUND_SPEED
    report = plan.result.plan
    grid, time = report.grid, report.time
    assert grid is not None and time is not None

    assert cells == 319
    assert grid.counts == (cells, round(150.0 / dx))
    assert grid.counts[1] == 150
    assert grid.dx == pytest.approx(dx, rel=1e-12)
    assert time.dt == pytest.approx(dt, rel=1e-12)
    assert plan.result.plan.lattice["tau1"] == pytest.approx(
        0.5 + 200.0 * dt / dx**2 / THETA_0, rel=1e-12
    )


def test_a_reference_length_finer_than_the_wavelength_sets_the_cell(
    tmp_path: Path,
) -> None:
    """
    ``reference.length`` is the problem's characteristic length, an obstacle's diameter
    for scattering: 10 m at 20 points across asks for 0.5 m cells, finer than the
    wavelength's 1.004 m, and binds; at 5 points across (2 m) the wavelength binds.
    """
    domain = "+case.discretization.spatial={length: [320.0, 150.0]}"
    obstacle = "++case.physics.parameters.reference.length=10.0"

    fine = resolved_grid(
        derive_xia(
            tmp_path / "fine",
            domain,
            obstacle,
            optimal=", points_per_reference_length: 20",
        ).result.plan
    )
    coarse = resolved_grid(
        derive_xia(
            tmp_path / "coarse",
            domain,
            obstacle,
            optimal=", points_per_reference_length: 5",
        ).result.plan
    )

    assert fine.dx == pytest.approx(0.5, rel=1e-12)
    assert fine.counts == (640, 300)
    assert coarse.counts[0] == 319


def test_a_derived_acoustic_grid_asks_for_the_domain_it_spans() -> None:
    missing = get_grid_optimizer("acoustic").missing_inputs(
        parameters={"kinematic_viscosity": 1.0},
        reference=FlowReference(),
        optimal_cfg=OptimalDerivationConfig(feature_length=0.1, sound_speed=340.0),
        domain_length=None,
    )

    assert missing == ["discretization.spatial.length (the domain)"]


def test_points_across_a_reference_length_ask_for_the_length() -> None:
    missing = get_grid_optimizer("acoustic").missing_inputs(
        parameters={"kinematic_viscosity": 1.0},
        reference=FlowReference(density=1.0),
        optimal_cfg=OptimalDerivationConfig(
            feature_length=0.1,
            sound_speed=340.0,
            points_per_reference_length=10,
        ),
        domain_length=(1.0, 1.0),
    )

    assert missing == [
        "reference.length (the length points_per_reference_length spans)"
    ]


def test_a_new_domain_makes_the_derived_grid_stale(tmp_path: Path) -> None:
    """The domain is an input of the derivation: the case that states the domain the grid
    was derived for runs on it, and one that now states 400 m is refused."""
    derive_xia(tmp_path, "+case.discretization.spatial={length: [320.0, 150.0]}")
    optimal = (
        "~case.discretization.spatial",
        "~case.discretization.temporal.resolution",
        "+case.discretization.optimal={"
        f"feature_length: {XIA_WAVELENGTH!r}, sound_speed: {XIA_SOUND_SPEED!r}, "
        "points_per_feature: 46}",
    )

    same = compose_after_optimal_derived(
        "acoustic/xia-homogeneous",
        "simulate",
        tmp_path,
        *optimal,
        "+case.discretization.spatial={length: [320.0, 150.0]}",
    )

    assert same.case.discretization.spatial.grid == [319, 150]
    with pytest.raises(ValueError, match="fingerprint"):
        compose_after_optimal_derived(
            "acoustic/xia-homogeneous",
            "simulate",
            tmp_path,
            *optimal,
            "+case.discretization.spatial={length: [400.0, 150.0]}",
        )
