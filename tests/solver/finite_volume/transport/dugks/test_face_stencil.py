# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Face stencils (`neurde/solver/finite_volume/transport/dugks/face_stencil.py`): padding a field
past its boundary, splitting it into the windows a face pass reads, and the face-
canonical layout.

Each operation is pinned to its definition as an explicit slice or index formula, for
fields of any rank.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from hypothesis import given
from neurde.config.common.boundary_conditions import OutflowFace, PeriodicFace
from neurde.fields import Fields
from neurde.solver.finite_volume.transport.dugks.face_axis import FaceAxis
from neurde.solver.finite_volume.transport.dugks.face_stencil import (
    FaceNeighbour,
    FacePassStencil,
    extend_face_normal,
    extend_face_stencil,
    extend_fields_with_normal_ghosts,
    face_node_fields,
    face_pair_divergence,
    face_tangent_dims,
    from_face_canonical,
    split_face_stencil,
    split_fields_normal_stencil,
    split_fields_tangent_stencil_one_axis,
    to_face_canonical,
)
from neurde.utils.layout import spatial_axis
from tests.support import strategies as st_k
from tests.support.assertions import ATOL, RTOL
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.finite_volume_solver import (
    face_stencil,
    finite_volume_solver,
    prepare_trial_dt,
)
from tests.support.solvers import build_finite_volume

SOURCES = ("boundary", "periodic", "endpoint")
SHAPE_3D_WITH_COMPONENTS = (3, 4, 5, 7)


def axis_slice(
    values: torch.Tensor, axis: int, start: int | None, stop: int | None
) -> torch.Tensor:
    index = [slice(None)] * values.ndim
    index[axis] = slice(start, stop)
    return values[tuple(index)]


def boundary_slabs(
    values: torch.Tensor, axis: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Constant ghost slabs, one cell thick, distinguishable from any interior value."""
    lower = torch.full_like(values.narrow(axis, 0, 1), -13.0)
    upper = torch.full_like(values.narrow(axis, values.shape[axis] - 1, 1), 17.0)
    return lower, upper


def extension_expected(
    values: torch.Tensor, axis: int, width: int, source: str
) -> tuple[torch.Tensor, dict[str, Any]]:
    """The padded field the definition gives, and the arguments that ask for it."""
    kwargs: dict[str, Any] = {"axis": axis, "width": width}
    if source == "boundary":
        lower, upper = boundary_slabs(values, axis)
        kwargs.update(lower=lower, upper=upper)
        return torch.cat(
            (lower,) * width + (values,) + (upper,) * width, dim=axis
        ), kwargs
    size = values.shape[axis]
    offsets = torch.arange(size + 2 * width) - width
    if source == "periodic":
        kwargs.update(lower_periodic=True, upper_periodic=True)
        indices = offsets.remainder(size)
    else:
        indices = offsets.clamp(min=0, max=size - 1)
    return values.index_select(axis, indices), kwargs


def face_window(width: int, offset: int) -> tuple[int | None, int | None]:
    last = 2 * width - 1
    return (None if offset == 0 else offset, None if offset == last else offset - last)


def split_expected(
    values: torch.Tensor, axis: int, width: int
) -> tuple[torch.Tensor, ...]:
    """The ``2 * width`` sliding windows of length ``n + 1`` along *axis*."""
    return tuple(
        axis_slice(values, axis, *face_window(width, offset))
        for offset in range(2 * width)
    )


def interior_window(width: int, offset: int) -> tuple[int | None, int | None]:
    start, stop_distance = width + offset, width - offset
    return (
        None if start == 0 else start,
        None if stop_distance == 0 else -stop_distance,
    )


def tangent_split_expected(
    values: torch.Tensor, normal_axis: int, tangent_axis: int, width: int
) -> tuple[torch.Tensor, ...]:
    """The four windows: the two normal ones, each at the two tangent neighbours."""
    normal_windows = [face_window(width, offset) for offset in (width - 1, width)]
    tangent_windows = [interior_window(width, offset) for offset in (-1, 1)]
    out = []
    for normal_window in normal_windows:
        for tangent_window in tangent_windows:
            index = [slice(None)] * values.ndim
            index[normal_axis] = slice(*normal_window)
            index[tangent_axis] = slice(*tangent_window)
            out.append(values[tuple(index)])
    return tuple(out)


# --------------------------------------------------------------------------- #
# Padding and splitting, for fields of any rank
# --------------------------------------------------------------------------- #


@pytest.mark.property
@pytest.mark.parametrize("source", SOURCES)
@given(case=st_k.stencil_fields(widths=(0, 1, 2, 3, 6)))
def test_extending_a_field_pads_it_by_the_boundary_formula(
    source: str, case: st_k.StencilField
) -> None:
    """A field extends by *width* cells either side: ghost slabs, a periodic wrap or an
    endpoint clamp, whichever source the boundary names."""
    expected, kwargs = extension_expected(case.values, case.axis, case.width, source)

    actual = extend_face_stencil(case.values, **kwargs)

    expected_shape = list(case.values.shape)
    expected_shape[case.axis] += 2 * case.width
    assert list(actual.shape) == expected_shape
    assert torch.equal(actual, expected)


@pytest.mark.property
@pytest.mark.parametrize("source", SOURCES)
@given(case=st_k.stencil_fields())
def test_a_padded_field_splits_into_sliding_face_windows(
    source: str, case: st_k.StencilField
) -> None:
    """After padding, the split yields ``2 * width`` windows, each one cell longer than
    the field along the axis, for every stacked tensor handed in."""
    padded, _ = extension_expected(case.values, case.axis, case.width, source)
    other = -padded

    windows = split_face_stencil((padded, other), axis=case.axis, width=case.width)

    assert len(windows) == 2
    for stacked, tensor in zip(windows, (padded, other), strict=True):
        assert len(stacked) == 2 * case.width
        for actual, expected in zip(
            stacked, split_expected(tensor, case.axis, case.width), strict=True
        ):
            assert actual.shape[case.axis] == case.values.shape[case.axis] + 1
            assert torch.equal(actual, expected)


@pytest.mark.property
@given(case=st_k.stencil_fields(tangent=True))
def test_the_tangent_split_takes_the_normal_windows_at_both_tangent_neighbours(
    case: st_k.StencilField,
) -> None:
    assert case.tangent_axis is not None
    padded = extend_face_stencil(case.values, axis=case.axis, width=case.width)
    padded = extend_face_stencil(padded, axis=case.tangent_axis, width=case.width)
    other = -padded

    windows = split_face_stencil(
        (padded, other),
        axis=case.axis,
        tangent_axis=case.tangent_axis,
        width=case.width,
    )

    for stacked, tensor in zip(windows, (padded, other), strict=True):
        expected = tangent_split_expected(
            tensor, case.axis, case.tangent_axis, case.width
        )
        assert len(stacked) == 4
        for actual, reference in zip(stacked, expected, strict=True):
            assert actual.shape[case.axis] == case.values.shape[case.axis] + 1
            assert (
                actual.shape[case.tangent_axis] == case.values.shape[case.tangent_axis]
            )
            assert torch.equal(actual, reference)


@pytest.mark.parametrize("radius", [1, 2, 3])
def test_a_normal_stencil_of_a_radius_holds_the_cells_a_reconstruction_of_it_reads(
    radius: int,
) -> None:
    """
    A reconstruction of radius ``r`` reads ``r`` cells beyond each cell of a face:

    the windows are ``2 (r + 1)`` of them, the cell on the left of the face in the ``r +
    1``-th.
    """
    width = radius + 1
    values = values_of((3, 7))
    extended = extend_fields_with_normal_ghosts(
        {"q": values},
        normal_dim=1,
        periodic=True,
        width=width,
    )

    slots = split_fields_normal_stencil(
        extended, normal_dim=1, field_names=("q",), width=width
    )["q"]

    expected = split_expected(extended["q"], 1, width)
    assert slots.width == width
    assert len(slots.cells) == 2 * width
    for actual, reference in zip(slots.cells, expected, strict=True):
        assert torch.equal(actual, reference)
    assert torch.equal(slots.left, slots.cells[radius])
    assert torch.equal(slots.right, slots.cells[radius + 1])
    # face 0 of the periodic cells: the left cell is the last one, then the ones before it
    for k in range(radius + 1):
        assert torch.equal(slots.cells[radius - k][..., 0], values[..., -1 - k])


@pytest.mark.parametrize("reach", [1, 2])
def test_a_tangent_stencil_holds_the_cells_at_each_distance_either_side(
    reach: int,
) -> None:
    """The tangent neighbours at distance ``d`` of the cell on a side of a face are the
    cell's own window rolled by ``d`` along the tangent axis, nearest first."""
    width = reach + 1
    values = values_of((5, 7))
    periodic = PeriodicFace(type="periodic")
    extended = extend_fields_with_normal_ghosts(
        {"q": values}, normal_dim=1, periodic=True, width=width
    )

    tangent = split_fields_tangent_stencil_one_axis(
        extended,
        field_names=("q",),
        tangent_axis=0,
        normal_dim=1,
        bc_tangent_low=periodic,
        bc_tangent_high=periodic,
        width=width,
        reach=reach,
    )["q"]

    left_minus, left_plus, right_minus, right_plus = tangent
    for windows in tangent:
        assert len(windows) == reach
    own = split_fields_normal_stencil(
        extended, normal_dim=1, field_names=("q",), width=width
    )["q"]
    for d in range(1, reach + 1):
        assert torch.equal(left_minus[d - 1], own.left.roll(d, dims=0))
        assert torch.equal(left_plus[d - 1], own.left.roll(-d, dims=0))
        assert torch.equal(right_minus[d - 1], own.right.roll(d, dims=0))
        assert torch.equal(right_plus[d - 1], own.right.roll(-d, dims=0))


def test_a_stencil_of_a_radius_counts_its_states_in_the_order_it_lists_them() -> None:
    from tests.support.finite_volume_solver import face_stencil as built

    run_cfg = compose_case(
        "testing/finite_volume_2d_uniform",
        [
            "case.discretization.spatial.grid=[6,6]",
            "case.solver.transport.reconstruction.muscl=true",
            "++case.solver.transport.reconstruction.scheme=teno5",
        ],
    )
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    fields = initial_fields(run_cfg, solver)
    prepare_trial_dt(solver, fields)
    pops = torch.zeros(1, int(solver.lattice.Q), 6, 6, dtype=torch.float64)

    stencil = built(solver, 0, fields, bar_plus={"ft": pops, "gt": pops})

    # two cells with two tangent neighbours on each of two sides, and two halos each side
    assert len(stencil.nodes()) == 2 * (1 + 2 * 2) + 2 * 2
    assert stencil.nodes()[-2:] == stencil.halos_right


def test_a_field_with_trailing_components_extends_and_splits_along_each_spatial_axis() -> (
    None
):
    """The component axis after the spatial ones is carried through untouched."""
    generator = torch.Generator().manual_seed(20260603)
    values = torch.randn(
        SHAPE_3D_WITH_COMPONENTS, generator=generator, dtype=torch.float64
    )
    for axis in range(3):
        extended = extend_face_stencil(values, axis=axis, width=2)
        (windows,) = split_face_stencil((extended,), axis=axis, width=2)
        for actual, expected in zip(
            windows, split_expected(extended, axis, 2), strict=True
        ):
            assert actual.shape[-1] == SHAPE_3D_WITH_COMPONENTS[-1]
            assert torch.equal(actual, expected)


@pytest.mark.property
@given(case=st_k.stencil_fields(max_rank=3, widths=(2,)))
def test_a_normal_extension_pads_with_the_ghost_states_and_splits_into_four_windows(
    case: st_k.StencilField,
) -> None:
    """
    Two ghost cells low and high, then the four windows ``(m1, left, right, p2)``:

    the left and right states of a face are the interior shifted by one against the
    other.
    """
    n = case.values.shape[case.axis]
    low = torch.full_like(case.values.narrow(case.axis, 0, 1), 99.0)
    high = torch.full_like(case.values.narrow(case.axis, 0, 1), -1.0)

    extended = extend_face_normal(case.values, low=low, high=high, normal_dim=case.axis)
    m1, left, right, p2 = split_face_stencil((extended,), axis=case.axis)[0]

    assert torch.equal(
        extended, torch.cat((low, low, case.values, high, high), dim=case.axis)
    )
    for window in (m1, left, right, p2):
        assert window.shape[case.axis] == n + 1
    assert torch.equal(
        axis_slice(left, case.axis, 1, -1), axis_slice(case.values, case.axis, None, -1)
    )
    assert torch.equal(
        axis_slice(right, case.axis, 1, -1), axis_slice(case.values, case.axis, 1, None)
    )


def test_a_ghost_slab_may_leave_out_the_normal_axis() -> None:
    ny, nx = 4, 6
    interior = torch.arange(ny * nx, dtype=torch.float64).reshape(ny, nx)
    low = torch.full((ny,), 99.0, dtype=torch.float64)
    high = torch.full((ny,), -1.0, dtype=torch.float64)

    extended = extend_face_normal(interior, low=low, high=high, normal_dim=1)

    assert extended.shape == (ny, nx + 4)
    assert torch.equal(extended[:, :2], low.unsqueeze(1).expand(ny, 2))
    assert torch.equal(extended[:, -2:], high.unsqueeze(1).expand(ny, 2))
    assert torch.equal(extended[:, 2:-2], interior)


# --------------------------------------------------------------------------- #
# The face-canonical layout and the flux divergence
# --------------------------------------------------------------------------- #


@pytest.mark.property
@given(layout=st_k.face_canonical_layouts())
def test_the_face_canonical_layout_moves_the_normal_last_and_round_trips(
    layout: tuple[torch.Tensor, int, int],
) -> None:
    values, rank, normal_dim = layout

    canonical = to_face_canonical(values, normal_dim=normal_dim)

    expected_shape = list(values.shape)
    expected_shape.append(expected_shape.pop(normal_dim))
    assert list(canonical.shape) == expected_shape
    # The tangents keep their physical order ahead of the normal.
    assert face_tangent_dims(canonical, n_tangent=rank - 1) == tuple(
        range(2, 2 + rank - 1)
    )
    assert torch.equal(from_face_canonical(canonical, normal_dim=normal_dim), values)
    if normal_dim == spatial_axis(rank - 1):
        assert torch.equal(canonical, values)


@pytest.mark.property
@given(case=st_k.stencil_fields(max_rank=3), spacing=st_k.finite_floats(0.01, 10.0))
def test_the_face_pair_divergence_is_the_flux_difference_over_the_spacing(
    case: st_k.StencilField, spacing: float
) -> None:
    left_flux = case.values
    right_flux = case.values + 0.5

    divergence = face_pair_divergence(
        left_flux, right_flux, normal_dim=case.axis, spacing=spacing
    )

    expected = (
        axis_slice(left_flux, case.axis, 1, None)
        - axis_slice(right_flux, case.axis, None, -1)
    ) / spacing
    torch.testing.assert_close(divergence, expected, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- #
# Assembling the slots of a face pass
# --------------------------------------------------------------------------- #


def test_normal_and_tangent_stencils_are_cut_from_the_same_extended_fields() -> None:
    generator = torch.Generator().manual_seed(4)
    ny, nx = 4, 6
    shapes = {"velocity": (2,), "temperature": (), "f": (8,), "g": (8,)}
    fields = {
        k: torch.randn(ny, nx, *s, generator=generator) for k, s in shapes.items()
    }
    ghost_low = {k: torch.randn(ny, *s, generator=generator) for k, s in shapes.items()}
    ghost_high = {
        k: torch.randn(ny, *s, generator=generator) for k, s in shapes.items()
    }

    extended = extend_fields_with_normal_ghosts(
        fields, ghost_low=ghost_low, ghost_high=ghost_high, normal_dim=1
    )
    normal = split_fields_normal_stencil(
        extended, normal_dim=1, field_names=("velocity", "temperature")
    )
    tangent = split_fields_tangent_stencil_one_axis(
        extended,
        field_names=("velocity",),
        tangent_axis=0,
        normal_dim=1,
        bc_tangent_low=OutflowFace(type="outflow"),
        bc_tangent_high=OutflowFace(type="outflow"),
    )

    velocity_extended = extend_face_normal(
        fields["velocity"],
        low=ghost_low["velocity"],
        high=ghost_high["velocity"],
        normal_dim=1,
    )
    _, left, right, _ = split_face_stencil((velocity_extended,), axis=1)[0]
    assert torch.equal(normal["velocity"].left, left)
    assert torch.equal(normal["velocity"].right, right)
    tangential = extend_face_stencil(extended["velocity"], axis=0)
    (reference,) = split_face_stencil((tangential,), axis=1, tangent_axis=0)
    assert torch.equal(tangent["velocity"][0][0], reference[0])
    assert torch.equal(tangent["velocity"][1][0], reference[1])


def test_a_face_pass_stencil_packs_its_tangent_nodes_along_a_last_axis() -> None:
    """Two tangent nodes per side stack to ``(..., Q, Nt)`` for the tangent MUSCL."""
    generator = torch.Generator().manual_seed(4)
    b, q, d, ny, nz, nxp1 = 1, 16, 3, 2, 3, 5
    population = (b, q, ny, nz, nxp1)
    observable = (b, 1, ny, nz, nxp1)

    def node() -> Fields:
        return face_node_fields(
            observables={
                "density": torch.rand(
                    *observable, generator=generator, dtype=torch.float64
                )
                + 0.1,
                "velocity": torch.randn(
                    b, d, ny, nz, nxp1, generator=generator, dtype=torch.float64
                ),
                "temperature": torch.rand(
                    *observable, generator=generator, dtype=torch.float64
                )
                + 0.1,
            },
            dists={
                "ft": torch.randn(
                    *population, generator=generator, dtype=torch.float64
                ),
                "gt": torch.randn(
                    *population, generator=generator, dtype=torch.float64
                ),
            },
        )

    def side() -> FaceNeighbour:
        return FaceNeighbour(
            cell=node(),
            tangent_minus=((node(),), (node(),)),
            tangent_plus=((node(),), (node(),)),
        )

    stencil = FacePassStencil(
        left=side(), right=side(), halos_left=(node(),), halos_right=(node(),)
    )

    assert stencil.n_tangent == 2
    assert stencil.has_tangent_muscl()
    for group in stencil.require_tangent_nodes():
        stacked = torch.stack([axis[0].dists["ft"] for axis in group], dim=-1)
        assert stacked.shape == (*population, 2)


# --------------------------------------------------------------------------- #
# What is refused
# --------------------------------------------------------------------------- #


def values_of(shape: tuple[int, ...]) -> torch.Tensor:
    return torch.arange(math.prod(shape), dtype=torch.float64).reshape(shape)


def test_periodic_on_one_side_only_is_refused() -> None:
    with pytest.raises(
        ValueError,
        match="Periodic normal boundaries require both lower and upper to be periodic.",
    ):
        extend_face_stencil(
            values_of((2, 3, 4)),
            axis=1,
            lower_periodic=True,
            axis_name="normal",
        )


def test_boundary_tensors_and_a_periodic_wrap_are_mutually_exclusive() -> None:
    values = values_of((3, 4))
    lower, upper = boundary_slabs(values, axis=1)

    with pytest.raises(
        ValueError, match="accepts either boundary tensors or a periodic wrap, not both"
    ):
        extend_face_stencil(
            values,
            axis=1,
            lower=lower,
            upper=upper,
            lower_periodic=True,
            upper_periodic=True,
        )


def test_a_boundary_extension_needs_both_boundary_tensors() -> None:
    values = values_of((3, 4))
    lower, _ = boundary_slabs(values, axis=1)

    with pytest.raises(
        ValueError, match="face-stencil boundary extension requires lower and upper"
    ):
        extend_face_stencil(values, axis=1, lower=lower)


@pytest.mark.parametrize("width", [0, -1])
def test_a_non_positive_split_width_is_refused(width: int) -> None:
    with pytest.raises(ValueError, match=f"split width must be positive, got {width}."):
        split_face_stencil((values_of((5,)),), width=width)


def test_a_tangent_split_along_the_normal_axis_is_refused() -> None:
    with pytest.raises(ValueError, match="face-stencil slice axes must be unique."):
        split_face_stencil((values_of((3, 4, 5)),), axis=1, tangent_axis=1)


def test_face_offsets_need_a_tangent_axis() -> None:
    with pytest.raises(ValueError, match="face_offsets require tangent_axis."):
        split_face_stencil((values_of((3, 4, 5)),), axis=1, face_offsets=(1, 2))


def test_a_negative_extension_width_is_refused() -> None:
    with pytest.raises(ValueError, match="width must be non-negative, got -1."):
        extend_face_stencil(values_of((5,)), axis=0, width=-1)


def test_an_axis_outside_the_field_is_refused() -> None:
    with pytest.raises(IndexError, match="axis 2 is out of bounds for tensor rank 2."):
        extend_face_stencil(values_of((3, 4)), axis=2)


def test_finite_volume_3d_tangent_stencils_follow_physical_tangent_order() -> None:
    """On an x-normal face the tangent nodes are ``(y, z)``, as ``FaceAxis`` says, so
    their BCs, velocity components and spacings pair with the right split."""
    run_cfg = compose_case(
        "testing/finite_volume_3d_uniform",
        [
            "case.discretization.spatial.grid=[4,5,6]",
            "case.discretization.spatial.length=[1.0,1.25,1.5]",
        ],
    )
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    fields = initial_fields(run_cfg, solver)
    prepare_trial_dt(solver, fields)
    temperature = fields.observables["temperature"]
    ramp_y = torch.arange(5, dtype=temperature.dtype).view(1, 1, 1, 5, 1)
    fields.observables["temperature"] = temperature + 0.1 * ramp_y
    pops = torch.zeros(1, int(solver.lattice.Q), 4, 5, 6, dtype=temperature.dtype)

    assert FaceAxis.from_grid(
        solver.context.grid, normal_axis=0, velocity_dim=3
    ).tangent_axes == (1, 2)
    stencil = face_stencil(solver, 0, fields, bar_plus={"ft": pops, "gt": pops})
    cell_T = stencil.left.cell.observables["temperature"]
    y_node_T, z_node_T = (
        axis[0].observables["temperature"] for axis in stencil.left.tangent_minus
    )
    assert not torch.equal(y_node_T, cell_T)
    assert torch.equal(z_node_T, cell_T)
