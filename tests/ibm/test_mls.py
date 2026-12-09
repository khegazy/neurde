# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
One-sided moving-least-squares transfer for continuum IBM (neurde/ibm/mls.py):

reproduction of polynomials, the stencil's own bookkeeping, and the bounded-weight
(Problem D) variants.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from hypothesis import given, settings
from neurde.ibm.forcing import (
    interpolate_at_markers,
    spread_from_markers,
)
from neurde.ibm.markers import box_surface_markers
from neurde.ibm.mls import (
    MlsStencil,
    build_mls_stencil,
    interpolate_mls,
    spread_mls,
)
from neurde.ibm.weights import calibrate_lagrangian_weights, sprint_error
from tests.support import strategies as st_k

GRID = (16, 40)
"""A channel 16 cells wide and 40 tall, with the bottom plate's fluid face at y =
9.5."""
FACE_Y = 9


def _bottom_face(
    grid: tuple[int, int] = GRID, *, markers: int | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Markers, arc lengths and normals of the fluid face of a one-cell plate at y = 9.

    The plate spans the width, or just *markers* cells of it (a face short enough for
    the bounded solve to stay cheap: its cost is per marker and per stencil node).
    """
    last = grid[0] - 1 if markers is None else 5 + markers - 1
    return box_surface_markers(
        low=[0 if markers is None else 5, FACE_Y],
        high=[last, FACE_Y],
        spatial_grid=grid,
        device=torch.device("cpu"),
        spacing=1.0,
        faces="channel",
    )


def _linear_in_y(grid: tuple[int, int], offset: float, slope: float) -> torch.Tensor:
    """``T(x, y) = offset + slope * y``, shaped ``(1, 1, nx, ny)``."""
    y = torch.arange(grid[1], dtype=torch.float64).view(1, 1, 1, grid[1])
    return (offset + slope * y).expand(1, 1, grid[0], grid[1]).contiguous()


def _linear_stencil(
    pos: torch.Tensor, nrm: torch.Tensor, grid: tuple[int, int] = GRID
) -> MlsStencil:
    return build_mls_stencil(
        pos,
        nrm,
        spatial_grid=grid,
        kernel="cosine_1_5",
        basis="linear",
        bound_weights=False,
    )


@pytest.mark.property
@given(offset=st_k.finite_floats(-1.0, 1.0), slope=st_k.finite_floats(0.1, 1.0))
@settings(max_examples=15)
def test_onesided_mls_reproduces_linear_better_than_halfspace(
    offset: float, slope: float
) -> None:
    """The linear MLS basis recovers a linear field at the face markers to roundoff,
    where plain half-space interpolation does not; its spread stays on the fluid
    side."""
    pos, ds, nrm = _bottom_face()
    field = _linear_in_y(GRID, offset, slope)
    truth = offset + slope * pos[:, 1]
    stencil = _linear_stencil(pos, nrm)

    half_space = interpolate_at_markers(
        field, pos, kernel="cosine_1_5", onesided=True, normals=nrm
    ).reshape(-1)
    mls = interpolate_at_markers(
        field, pos, kernel="cosine_1_5", mls_stencil=stencil
    ).reshape(-1)
    spread = spread_from_markers(
        torch.ones(1, 1, pos.shape[0], dtype=torch.float64),
        pos,
        ds,
        spatial_grid=GRID,
        batch=1,
        kernel="cosine_1_5",
        mls_stencil=stencil,
    )

    error_mls = float((mls - truth).abs().max())
    assert error_mls < 1e-10
    assert error_mls < float((half_space - truth).abs().max())
    assert float(spread[..., : FACE_Y + 1].abs().max()) == 0.0
    assert float(spread[..., FACE_Y + 1 :].abs().max()) > 0.0


def test_calibrated_weights_close_the_sprint_error_on_the_mls_stencil() -> None:
    pos, ds, nrm = _bottom_face()
    stencil = _linear_stencil(pos, nrm)

    weights = calibrate_lagrangian_weights(
        pos,
        spatial_grid=GRID,
        method="reciprocal",
        geometric_delta_s=ds,
        kernel="cosine_1_5",
        mls_stencil=stencil,
    )

    error = sprint_error(
        pos, weights, spatial_grid=GRID, kernel="cosine_1_5", mls_stencil=stencil
    )
    assert float(error.max()) < 1e-4


def test_mls_stencil_is_a_partition_of_unity_on_the_fluid_side() -> None:
    """
    The built stencil is its own public record: every valid node lies on the fluid side
    of the face, the weights sum to one, and interpolation is their gather-and-sum.
    """
    pos, ds, nrm = _bottom_face()
    stencil = _linear_stencil(pos, nrm)
    field = torch.rand(1, 1, *GRID, generator=torch.Generator().manual_seed(0)).double()

    interpolated = interpolate_mls(field, stencil)
    spread = spread_mls(
        torch.ones(1, 1, pos.shape[0], dtype=torch.float64),
        ds,
        stencil,
        spatial_grid=GRID,
        batch=1,
    )

    assert bool((stencil.indices[..., 1][stencil.mask] > FACE_Y).all())
    sums = (stencil.weights * stencil.mask).sum(dim=-1)
    torch.testing.assert_close(sums, torch.ones_like(sums), atol=1e-10, rtol=0.0)
    gathered = field[0, 0][stencil.indices[..., 0], stencil.indices[..., 1]]
    expected = (stencil.weights * stencil.mask * gathered).sum(dim=-1)
    torch.testing.assert_close(interpolated.reshape(-1), expected, atol=1e-12, rtol=0.0)
    torch.testing.assert_close(spread.sum(), ds.sum(), atol=1e-10, rtol=0.0)


def _bounded(
    pos: torch.Tensor, nrm: torch.Tensor, **bounds: float | bool | str
) -> MlsStencil:
    options: dict[str, Any] = {
        "kernel": "cosine_1_5",
        "basis": "linear",
        "bound_weights": True,
        **bounds,
    }
    return build_mls_stencil(pos, nrm, spatial_grid=GRID, **options)


def _live_weights(stencil: MlsStencil) -> torch.Tensor:
    return torch.where(stencil.mask, stencil.weights, 0.0)


def test_bounds_that_contain_the_unconstrained_weights_change_nothing() -> None:
    """Bhalla's Problem D is inactive when the box already holds the weights."""
    pos, _, nrm = _bottom_face()
    unbound = _linear_stencil(pos, nrm)
    low = float(_live_weights(unbound).min()) - 0.05
    high = float(_live_weights(unbound).max()) + 0.05

    identity = _bounded(pos, nrm, psi_min=low, psi_max=high)

    torch.testing.assert_close(identity.weights, unbound.weights, atol=1e-12, rtol=0.0)


def test_feasible_bounds_keep_the_moments_exact() -> None:
    """Feasible bounds on this stencil still reproduce a linear field to solver
    tolerance."""
    pos, _, nrm = _bottom_face(markers=4)
    feasible = _bounded(pos, nrm, kernel="peskin_6", psi_min=-0.07, psi_max=0.5)

    sampled = interpolate_at_markers(
        _linear_in_y(GRID, 0.0, 1.0), pos, kernel="peskin_6", mls_stencil=feasible
    ).reshape(-1)

    assert float(_live_weights(feasible).min()) >= -0.07 - 1e-8
    assert float(_live_weights(feasible).max()) <= 0.5 + 1e-8
    assert float((sampled - pos[:, 1]).abs().max()) < 1e-8


def test_nonnegative_weights_are_infeasible_for_a_linear_basis_and_stay_bounded() -> (
    None
):
    """Strict ``psi >= 0`` has an empty admissible set on a half-space with the linear
    basis (Bhalla's Case 4): the penalty continuation keeps the bounds and accepts a
    moment residual."""
    pos, _, nrm = _bottom_face()
    bound = _bounded(pos, nrm, psi_min=0.0, psi_max=0.75)

    sampled = interpolate_at_markers(
        _linear_in_y(GRID, 0.0, 1.0), pos, kernel="cosine_1_5", mls_stencil=bound
    ).reshape(-1)

    assert float(_live_weights(bound).min()) >= -1e-10
    assert float(_live_weights(bound).max()) <= 0.75 + 1e-8
    assert float((sampled - pos[:, 1]).abs().max()) < 2.0


def test_nonnegative_constant_basis_weights_preserve_the_zeroth_moment() -> None:
    """A constant basis with ``psi >= 0`` is feasible (partition of unity): ``sum psi =
    1``."""
    pos, _, nrm = _bottom_face()
    constant = _bounded(pos, nrm, basis="constant", psi_min=0.0)

    sums = (constant.weights * constant.mask.to(constant.weights.dtype)).sum(dim=-1)

    torch.testing.assert_close(sums, torch.ones_like(sums), atol=1e-10, rtol=0.0)
    assert float(_live_weights(constant).min()) >= -1e-12
