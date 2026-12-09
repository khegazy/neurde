# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Shared optimal-scale machinery: resolve_N, solve_N_for_tau, slip_N_bounds."""

from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from neurde.config.common.discretization import OptimalDerivationConfig
from neurde.units.flow_reference import FlowReference
from neurde.units.optimal import (
    bgk_stable_tau,
    resolve_N,
    slip_N_bounds,
    solve_N_for_tau,
)
from neurde.units.tolerances import ToleranceConfig
from tests.support import strategies as st_k
from tests.support.physics import lattice

LAT_REF_TEMPERATURE = 1.0 / 3.0


@pytest.mark.property
@given(
    tau_target=st_k.time_scales(),
    reynolds=st_k.reynolds_numbers(),
    u_l=st_k.finite_floats(0.005, 0.2),
    theta=st_k.lattice_reference_temperatures(),
)
@settings(max_examples=50)
def test_solve_n_for_tau_inverts_master_relation(
    tau_target: float, reynolds: float, u_l: float, theta: float
) -> None:
    """``N = (tau - 1/2) theta Re / u_l`` inverts ``tau = 1/2 + nu_l / theta`` with
    ``nu_l = u_l N / Re``, for any Re, u_l, tau target and theta."""
    n = solve_N_for_tau(
        tau_target, reynolds=reynolds, u_l=u_l, lat_ref_temperature=theta
    )

    assert n == pytest.approx((tau_target - 0.5) * theta * reynolds / u_l, rel=1e-12)
    assert 0.5 + (u_l * n / reynolds) / theta == pytest.approx(tau_target, rel=1e-12)


def test_the_slip_bounds_of_a_resolved_flow_have_no_upper_edge() -> None:
    """``A = 16 u^2 / (3 Re^2 theta^2) = 3.0e-6`` is under the tolerance, so only the
    resolution ``N >= 1 / sqrt(A + tol)`` binds."""
    low, high = slip_N_bounds(0.01, 200.0, 0.05, LAT_REF_TEMPERATURE)
    assert low == pytest.approx(9.9985, abs=1e-4)
    assert math.isinf(high)


def test_the_slip_bounds_of_a_viscous_flow_are_a_window() -> None:
    """``A = 0.12`` at Re = 1 is over the tolerance: the slip is ``|A - 1/N^2|``, within
    0.01 only for ``1 / sqrt(0.13) <= N <= 1 / sqrt(0.11)``."""
    low, high = slip_N_bounds(0.01, 1.0, 0.05, LAT_REF_TEMPERATURE)
    assert low == pytest.approx(1.0 / math.sqrt(0.13), rel=1e-12)
    assert high == pytest.approx(1.0 / math.sqrt(0.11), rel=1e-12)


def test_resolve_n_tau_target_binds_when_stated() -> None:
    n, binding, audit = resolve_N(
        reynolds=200.0,
        u_l=0.05,
        lat_ref_temperature=LAT_REF_TEMPERATURE,
        optimal_cfg=OptimalDerivationConfig(tau_target=0.809),
    )
    assert binding == "tau_target"
    assert n == math.ceil(solve_N_for_tau(0.809, 200.0, 0.05, LAT_REF_TEMPERATURE))
    assert any("tau_target" in line for line in audit)


def test_resolve_n_with_nothing_to_size_the_grid_raises() -> None:
    with pytest.raises(ValueError, match="nothing sizes the grid"):
        resolve_N(
            reynolds=200.0,
            u_l=0.05,
            lat_ref_temperature=LAT_REF_TEMPERATURE,
            optimal_cfg=OptimalDerivationConfig(),
        )


def test_stability_alone_does_not_size_the_grid() -> None:
    """The stable relaxation time bounds N from below and says nothing of accuracy."""
    with pytest.raises(ValueError, match="nothing sizes the grid"):
        resolve_N(
            reynolds=200.0,
            u_l=0.05,
            lat_ref_temperature=LAT_REF_TEMPERATURE,
            stable_tau=0.52,
            optimal_cfg=OptimalDerivationConfig(),
        )


def test_resolve_n_stability_binds_over_a_coarser_target() -> None:
    n, binding, audit = resolve_N(
        reynolds=200.0,
        u_l=0.05,
        lat_ref_temperature=LAT_REF_TEMPERATURE,
        stable_tau=0.7,
        optimal_cfg=OptimalDerivationConfig(tau_target=0.55),
    )
    assert binding == "stability"
    assert n == math.ceil(solve_N_for_tau(0.7, 200.0, 0.05, LAT_REF_TEMPERATURE))
    assert any("stability" in line and "binding" in line for line in audit)


def test_resolve_n_kolmogorov_resolves_the_smallest_scale() -> None:
    """``N = Re^(3/4) / spacing``: 1000 cells at Re = 1e4 for a spacing of one
    Kolmogorov length, 477 for 2.1."""
    n, binding, _ = resolve_N(
        reynolds=1e4,
        u_l=0.05,
        lat_ref_temperature=LAT_REF_TEMPERATURE,
        optimal_cfg=OptimalDerivationConfig(resolve_kolmogorov=True),
    )
    assert (n, binding) == (1000, "kolmogorov")
    coarse, _, _ = resolve_N(
        reynolds=1e4,
        u_l=0.05,
        lat_ref_temperature=LAT_REF_TEMPERATURE,
        optimal_cfg=OptimalDerivationConfig(
            resolve_kolmogorov=True, kolmogorov_spacing=2.1
        ),
    )
    assert coarse == 477


def test_resolve_n_slip_binds_and_is_refused_when_another_constraint_overshoots() -> (
    None
):
    n, binding, _ = resolve_N(
        reynolds=1.0,
        u_l=0.05,
        lat_ref_temperature=LAT_REF_TEMPERATURE,
        optimal_cfg=OptimalDerivationConfig(slip_tolerance=0.01),
    )
    assert (n, binding) == (3, "slip")
    with pytest.raises(ValueError, match="no grid holds the wall slip"):
        resolve_N(
            reynolds=1.0,
            u_l=0.05,
            lat_ref_temperature=LAT_REF_TEMPERATURE,
            optimal_cfg=OptimalDerivationConfig(slip_tolerance=0.01, tau_target=2.0),
        )


def test_resolve_n_points_per_feature_can_bind() -> None:
    # a fine feature forces a large N that dominates the tau target:
    # 40 * 1.0 / 0.01 = 4000 points
    n, binding, _ = resolve_N(
        reynolds=10.0,
        u_l=0.05,
        lat_ref_temperature=LAT_REF_TEMPERATURE,
        char_length_p=1.0,
        optimal_cfg=OptimalDerivationConfig(
            tau_target=0.809, points_per_feature=40, feature_length=0.01
        ),
    )
    assert binding == "points_per_feature"
    assert n == 4000


def test_resolve_n_cell_reynolds_can_bind() -> None:
    n, binding, _ = resolve_N(
        reynolds=1e5,
        u_l=0.05,
        lat_ref_temperature=LAT_REF_TEMPERATURE,
        optimal_cfg=OptimalDerivationConfig(cell_reynolds_max=10.0),
    )
    assert binding == "cell_reynolds"
    assert n == math.ceil(1e5 / 10.0)


def test_resolve_n_boundary_layer_opt_in() -> None:
    n, binding, _ = resolve_N(
        reynolds=1e4,
        u_l=0.05,
        lat_ref_temperature=LAT_REF_TEMPERATURE,
        optimal_cfg=OptimalDerivationConfig(
            resolve_boundary_layer=True, n_boundary_layer_points=10
        ),
    )
    assert binding == "boundary_layer"
    assert n == math.ceil(10 * math.sqrt(1e4))


def test_resolve_n_max_grid_raises_with_remediation() -> None:
    with pytest.raises(ValueError, match="exceeds max_grid"):
        resolve_N(
            reynolds=5e4,
            u_l=0.05,
            lat_ref_temperature=LAT_REF_TEMPERATURE,
            optimal_cfg=OptimalDerivationConfig(tau_target=0.809, max_grid=100),
        )


def test_the_stable_time_scale_rises_with_the_flow_speed() -> None:
    d2q9 = lattice("D2Q9")
    tolerances = ToleranceConfig()
    slow = bgk_stable_tau(d2q9, 0.03, tolerances)
    fast = bgk_stable_tau(d2q9, 0.1, tolerances)
    assert slow is not None and fast is not None
    assert 0.5 < slow < fast < 0.7


def test_a_flow_past_the_stability_margin_has_no_stable_time_scale() -> None:
    d2q9 = lattice("D2Q9")
    with pytest.raises(ValueError, match="stability_margin"):
        bgk_stable_tau(d2q9, 0.25, ToleranceConfig())
    assert bgk_stable_tau(d2q9, 0.25, ToleranceConfig(stability_margin=1.0)) is not None
    with pytest.raises(ValueError, match="above the stable speed"):
        bgk_stable_tau(d2q9, 0.45, ToleranceConfig(stability_margin=1.0))


def test_reference_reynolds_explicit_and_derived() -> None:
    from neurde.units.optimal import resolve_reynolds_for_optimal

    assert resolve_reynolds_for_optimal(FlowReference(), {"reynolds": 200.0}) == 200.0
    assert resolve_reynolds_for_optimal(
        FlowReference(velocity=0.2, length=0.1),
        {"kinematic_viscosity": 1e-4},
    ) == pytest.approx(200.0)


def test_reference_reynolds_underdetermined_raises() -> None:
    from neurde.units.optimal import resolve_reynolds_for_optimal

    with pytest.raises(ValueError, match="Reynolds"):
        resolve_reynolds_for_optimal(FlowReference(velocity=0.2), {})
