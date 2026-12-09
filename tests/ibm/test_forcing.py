# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Direct forcing, interpolation and spreading for continuum IBM
(neurde/ibm/forcing.py)."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from hypothesis import given, settings
from neurde.ibm.delta import (
    DELTA_KERNELS,
    PESKIN_4,
    get_delta_kernel,
)
from neurde.ibm.forcing import (
    effective_boundary_positions,
    interpolate_at_markers,
    multi_direct_surface_force,
    reconstruct_dirichlet_targets,
    resolve_acceleration,
    solid_inward_shift,
    spread_from_markers,
)
from neurde.ibm.markers import (
    box_surface_markers,
    cylinder_surface_markers,
)
from neurde.simulation.access import kinetic_solver_of
from tests.support import strategies as st_k
from tests.support.solvers import fresh_solver_for

KERNELS = tuple(DELTA_KERNELS)
CHANNEL_FACE: dict[str, Any] = {
    "low": [0, 9],
    "high": [47, 9],
    "spatial_grid": (48, 120),
}


def _noslip_residual_after_force(
    *,
    acceleration: float | str,
    force_iterations: int,
    kernel: str = "peskin_4",
) -> float:
    """Max |u_ib − u_d| after one provisional velocity correction ``u ← u* + F/ρ``
    (fractional-step style; measures DF residual)."""
    grid = (48, 48)
    pos, ds, _nrm = cylinder_surface_markers(
        center=[24.0, 24.0],
        radius=8.0,
        spatial_grid=grid,
        device=torch.device("cpu"),
        spacing=1.0,
    )
    velocity = torch.zeros(1, 2, *grid, dtype=torch.float64)
    velocity[:, 0] = 0.05
    density = torch.ones(1, 1, *grid, dtype=torch.float64)
    u_d = torch.zeros(1, 2, pos.shape[0], dtype=torch.float64)
    force, _lam, _u_ib = multi_direct_surface_force(
        velocity,
        density,
        pos,
        ds,
        u_d,
        kernel=kernel,
        stiffness=1.0,
        acceleration=acceleration,
        force_iterations=force_iterations,
    )
    u_corr = velocity + force / density
    u_ib = interpolate_at_markers(u_corr, pos, kernel=kernel)
    return float((u_ib - u_d).abs().max())


def test_acceleration_auto_reduces_noslip_residual():
    """Ω = 1/C_s beats unaccelerated ω = 1 on a cylinder in uniform flow."""
    err_1 = _noslip_residual_after_force(acceleration=1.0, force_iterations=1)
    err_auto = _noslip_residual_after_force(acceleration="auto", force_iterations=1)
    # Paper: ~10× with φ₄; require a clear improvement (not necessarily 10×).
    assert err_auto < 0.35 * err_1
    assert err_auto < 5e-3


def test_force_iterations_further_reduce_noslip_residual():
    """Multi-direct iterations tighten noslip beyond single-shot auto ω."""
    err_1 = _noslip_residual_after_force(acceleration="auto", force_iterations=1)
    err_5 = _noslip_residual_after_force(acceleration="auto", force_iterations=5)
    assert err_5 < 0.5 * err_1
    assert err_5 < 1e-3


def test_fodibm_r_target_reconstruction_overshoots_dirichlet():
    """
    FODIBM-R: inward X* + projection → Dirichlet target past geometric BC.

    For noslip with fluid velocity > 0 at P, reconstructed u^Vt is negative
    [@Mao2026, Eqs. 26-27].
    """
    from neurde.ibm.forcing import (
        effective_boundary_positions,
        solid_inward_shift,
    )

    pos, _ds, nrm = box_surface_markers(
        low=[0, 9],
        high=[47, 9],
        spatial_grid=(48, 120),
        device=torch.device("cpu"),
        spacing=1.0,
        faces="channel",
    )
    x_star = effective_boundary_positions(
        pos,
        kernel="cosine_1_5",
        onesided=True,
        onesided_side="solid",
        normals=nrm,
    )
    d_bv = solid_inward_shift(pos, x_star, nrm)
    assert float(d_bv.mean()) > 0.05  # effective boundary inside solid
    # Geometric BC u=0; fluid probe u=1 → reconstructed target < 0.
    u_b = torch.zeros(1, 1, pos.shape[0], dtype=torch.float64)
    u_p = torch.ones(1, 1, pos.shape[0], dtype=torch.float64)
    u_v = reconstruct_dirichlet_targets(u_b, u_p, d_bv=d_bv, d_pb=1.5)
    assert float(u_v.max()) < 0.0
    assert float(u_v.mean()) < -0.01


@pytest.mark.parametrize("kernel", KERNELS)
def test_interpolation_and_spreading_in_3d(kernel: str) -> None:
    """A constant 3D field interpolates exactly and spreads its markers' total."""
    grid = (24, 24, 24)
    components = torch.tensor([0.25, -0.1, 0.05], dtype=torch.float64)
    field = components.reshape(1, 3, 1, 1, 1).expand(1, 3, *grid).contiguous()
    # Sparse markers near the centre, so the mass check sees no wrap.
    pos = torch.tensor(
        [
            [12.0, 12.0, 12.0],
            [13.5, 12.0, 12.0],
            [12.0, 13.5, 12.0],
            [12.0, 12.0, 13.5],
        ],
        dtype=torch.float64,
    )
    ds = torch.ones(pos.shape[0], dtype=torch.float64)

    sampled = interpolate_at_markers(field, pos, kernel=kernel)
    euler = spread_from_markers(
        torch.ones(1, 1, pos.shape[0], dtype=torch.float64),
        pos,
        ds,
        spatial_grid=grid,
        batch=1,
        kernel=kernel,
    )

    torch.testing.assert_close(
        sampled,
        components.reshape(1, 3, 1).expand_as(sampled),
        rtol=0.0,
        atol=1e-12,
    )
    assert abs(float(euler.sum()) - float(ds.sum())) / float(ds.sum()) < 0.05


@pytest.mark.parametrize(
    ("acceleration", "expected"),
    [("auto", 8.0 / 3.0), (1.0, 1.0), (None, 1.0)],
    ids=["auto-is-omega-opt", "stated", "none-is-unaccelerated"],
)
def test_resolve_acceleration(
    acceleration: float | str | None, expected: float
) -> None:
    assert resolve_acceleration(PESKIN_4, acceleration) == pytest.approx(
        expected, abs=1e-14
    )


@pytest.mark.parametrize(
    ("side", "ones_on", "empty_on"),
    [
        pytest.param("fluid", slice(10, None), slice(None, 10), id="fluid-halfspace"),
        pytest.param("solid", slice(None, 10), slice(10, None), id="solid-halfspace"),
    ],
)
def test_onesided_transfer_stays_on_its_halfspace(
    side: str, ones_on: slice, empty_on: slice
) -> None:
    """
    A one-sided transfer samples and spreads on its own side of a face only: a field of
    one on that side interpolates to one (two-sided interpolation averages in the
    other side's zeros), and a unit spread leaves the other side empty.
    """
    pos, ds, nrm = box_surface_markers(
        **CHANNEL_FACE,
        device=torch.device("cpu"),
        spacing=1.0,
        faces="channel",
    )
    assert torch.allclose(nrm[:, 1], torch.ones_like(nrm[:, 1]))
    field = torch.zeros(1, 1, 48, 120, dtype=torch.float64)
    field[..., ones_on] = 1.0
    transfer: dict[str, Any] = {
        "kernel": "cosine_1_5",
        "onesided": True,
        "onesided_side": side,
    }

    sampled = interpolate_at_markers(field, pos, normals=nrm, **transfer)
    two_sided = interpolate_at_markers(field, pos, kernel="cosine_1_5")
    spread = spread_from_markers(
        torch.ones(1, 1, pos.shape[0], dtype=torch.float64),
        pos,
        ds,
        spatial_grid=(48, 120),
        batch=1,
        normals=nrm,
        **transfer,
    )

    assert float(sampled.min()) > 0.99
    assert float(sampled.mean()) > float(two_sided.mean())
    assert float(spread[..., empty_on].abs().max()) == 0.0
    assert float(spread[..., ones_on].abs().max()) > 0.0


def test_zero_stiffness_disables_the_direct_force() -> None:
    grid = (32, 32)
    pos, ds, _ = cylinder_surface_markers(
        center=[16.0, 16.0],
        radius=6.0,
        spatial_grid=grid,
        device=torch.device("cpu"),
        spacing=1.0,
    )
    velocity = torch.zeros(1, 2, *grid, dtype=torch.float64)
    velocity[:, 0] = 0.05
    density = torch.ones(1, 1, *grid, dtype=torch.float64)
    wall = torch.zeros(1, 2, pos.shape[0], dtype=torch.float64)

    force, _, _ = multi_direct_surface_force(
        velocity, density, pos, ds, wall, kernel="peskin_4", stiffness=0.0
    )

    assert float(force.abs().max()) == 0.0


@pytest.mark.property
@pytest.mark.parametrize("kernel", KERNELS)
@given(
    values=st_k.signed_tensor((2,), bound=1.0),
)
@settings(max_examples=10)
def test_interpolating_a_constant_field_returns_the_constant(
    kernel: str, values: torch.Tensor
) -> None:
    """Partition of unity makes interpolation exact on a constant field, per
    component."""
    pos, _, _ = cylinder_surface_markers(
        center=[16.0, 16.0],
        radius=6.0,
        spatial_grid=(32, 32),
        device=torch.device("cpu"),
        spacing=1.0,
    )
    field = values.reshape(1, 2, 1, 1).expand(1, 2, 32, 32).contiguous()

    sampled = interpolate_at_markers(field, pos, kernel=kernel)

    torch.testing.assert_close(
        sampled, values.reshape(1, 2, 1).expand_as(sampled), rtol=0.0, atol=1e-12
    )


@pytest.mark.property
@pytest.mark.parametrize("kernel", KERNELS)
@given(strengths=st_k.positive_tensor((1, 1, 40), low=0.1, high=10.0))
@settings(max_examples=10)
def test_spreading_conserves_the_lagrangian_total(
    kernel: str, strengths: torch.Tensor
) -> None:
    """The Eulerian field sums to the markers' own total, ``sum lambda ds``."""
    grid = (40, 40)
    pos, ds, _ = cylinder_surface_markers(
        center=[20.0, 20.0],
        radius=5.0,
        spatial_grid=grid,
        device=torch.device("cpu"),
        spacing=0.8,
    )
    lam = strengths[..., : pos.shape[0]]
    lam = torch.cat([lam, lam.new_ones(1, 1, pos.shape[0] - lam.shape[-1])], dim=-1)

    euler = spread_from_markers(lam, pos, ds, spatial_grid=grid, batch=1, kernel=kernel)

    torch.testing.assert_close(euler.sum(), (lam[0, 0] * ds).sum(), rtol=1e-3, atol=0.0)


def _fodibm_r_slip_metrics(*ibm: str) -> dict[str, float]:
    """
    One-shot direct-forcing residual at the geometric boundary (Mao section 3.2 style).

    A uniform freestream past a cylinder in a real solver; after ``u <- u* + F/rho``
    the velocity is interpolated at the geometric markers with the *isotropic* kernel,
    which scores the boundary itself and not the effective position ``X*``. *ibm* are
    ``case.obstacles.0.ibm.*`` overrides.
    """
    grid = (48, 48)
    solver = fresh_solver_for(
        "ibm/cylinder_stationary",
        "case.discretization.spatial.grid=[48,48]",
        "case.obstacles.0.center={cell:[24,24]}",
        "case.obstacles.0.radius=8",
        "case.obstacles.0.ibm.interior=fluid",
        "++case.obstacles.0.ibm.weight_calibration=reciprocal",
        *(f"++case.obstacles.0.ibm.{override}" for override in ibm),
    )
    solver = kinetic_solver_of(solver)
    manager = solver.obstacles.immersed
    assert manager is not None
    obstacle = manager.obstacles[0]
    assert obstacle.positions is not None and obstacle.normals is not None
    velocity = torch.zeros(1, 2, *grid, dtype=torch.float64)
    velocity[:, 0] = 0.05
    fields = solver.make_fields(
        observables={
            "velocity": velocity,
            "density": torch.ones(1, 1, *grid, dtype=torch.float64),
        },
        units="lattice",
    )

    force, _ = manager.assemble_sources(fields, include_energy=False)

    assert force is not None
    u_ib = interpolate_at_markers(
        velocity + force,
        obstacle.positions,
        kernel=get_delta_kernel(obstacle.ibm.delta),
        onesided=False,
    )
    transfer = obstacle.transfer_kwargs()
    if transfer["onesided"]:
        x_star = effective_boundary_positions(
            obstacle.positions, kernel=get_delta_kernel(obstacle.ibm.delta), **transfer
        )
        d_bv = float(
            solid_inward_shift(obstacle.positions, x_star, obstacle.normals).mean()
        )
    else:
        d_bv = 0.0
    return {
        "slip": float(u_ib.norm(dim=1).mean() / 0.05),
        "d_bv": d_bv,
        "Fx": float(force[:, 0].sum()),
    }


def test_fodibm_r_ablation_improves_geometric_noslip() -> None:
    """Assemble-level A/B: ``onesided_solid`` shifts ``X*`` inward and FODIBM-R target
    reconstruction cuts the geometric slip [@Mao2026]."""
    isotropic = _fodibm_r_slip_metrics()
    solid = _fodibm_r_slip_metrics("transfer=onesided_solid")
    reconstructed = _fodibm_r_slip_metrics(
        "transfer=onesided_solid", "target_reconstruction=true"
    )

    assert solid["d_bv"] > 0.2  # the effective boundary is inside the cylinder
    assert isotropic["d_bv"] < 0.05
    assert reconstructed["slip"] < solid["slip"]
    assert isotropic["Fx"] < 0.0 and solid["Fx"] < 0.0 and reconstructed["Fx"] < 0.0
