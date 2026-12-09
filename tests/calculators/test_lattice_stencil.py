# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The lattice stencil of a grid (`neurde.calculators.stencil.LatticeStencil`): the
gradient and the divergence it takes, checked against the definition written with
clamped reads and rolls and not with the index tables that production builds, and the
one rule it has at an open face."""

from __future__ import annotations

import pytest
import torch
from neurde.calculators.stencil import LatticeStencil
from neurde.lattice import Lattice
from neurde.utils.differences import TAN_HALF_SYMBOL, derivative_weights
from tests.support.contexts import sharded_domain
from tests.support.lbm import lbm_solver
from tests.support.solvers import solver_for

GRID = (12, 10)
WRAPS = [frozenset({0, 1}), frozenset({0}), frozenset({1}), frozenset()]


def _stencil(wrap: frozenset[int]) -> LatticeStencil:
    solver = lbm_solver(solver_for("testing/minimal"))
    return LatticeStencil(solver.context.layout, solver.lattice, wrap)


def _read(
    field: torch.Tensor, link: tuple[int, ...], wrap: frozenset[int]
) -> torch.Tensor:
    """``field(x + link)``: an axis in *wrap* wraps, any other repeats its edge cell."""
    out = field
    for axis, step in enumerate(link):
        dim = axis + 2
        if step == 0:
            continue
        if axis in wrap:
            out = torch.roll(out, shifts=-step, dims=dim)
        else:
            cells = (torch.arange(out.shape[dim]) + step).clamp(0, out.shape[dim] - 1)
            out = out.index_select(dim, cells)
    return out


def _links(lattice: Lattice) -> list[tuple[float, tuple[int, ...]]]:
    """The weight and the integer link of each lattice direction."""
    return list(
        zip(
            lattice.static_weights.tolist(),
            map(tuple, lattice.integer_links.tolist()),
            strict=True,
        )
    )


def _gradient(
    lattice: Lattice, field: torch.Tensor, wrap: frozenset[int]
) -> torch.Tensor:
    """``(1 / theta) sum_q w_q c_q f(x + c_q)`` of a scalar field, by the definition."""
    components = [torch.zeros_like(field) for _ in range(lattice.D)]
    for weight, link in _links(lattice):
        shifted = _read(field, link, wrap)
        for axis, step in enumerate(link):
            components[axis] = components[axis] + weight * step * shifted
    return torch.cat(components, dim=1) / lattice.reference_temperature


def _divergence(
    lattice: Lattice, vector: torch.Tensor, wrap: frozenset[int]
) -> torch.Tensor:
    """
    ``(1 / theta) sum_q w_q c_q .

    F(x + c_q)`` of a vector field, by the definition.
    """
    total = torch.zeros_like(vector[:, :1])
    for weight, link in _links(lattice):
        shifted = _read(vector, link, wrap)
        for axis, step in enumerate(link):
            total = total + weight * step * shifted[:, axis : axis + 1]
    return total / lattice.reference_temperature


@pytest.mark.parametrize("wrap", WRAPS, ids=lambda w: f"wraps_{sorted(w)}")
def test_the_gradient_is_the_stencil_over_the_cells_that_wrap_or_repeat(
    wrap: frozenset[int],
) -> None:
    stencil = _stencil(wrap)
    generator = torch.Generator().manual_seed(0)
    field = torch.randn(2, 1, *GRID, generator=generator, dtype=torch.float64)

    torch.testing.assert_close(
        stencil.gradient(field), _gradient(stencil.lattice, field, wrap)
    )


@pytest.mark.parametrize("wrap", WRAPS, ids=lambda w: f"wraps_{sorted(w)}")
def test_the_divergence_is_the_stencil_over_the_same_cells(
    wrap: frozenset[int],
) -> None:
    stencil = _stencil(wrap)
    generator = torch.Generator().manual_seed(1)
    vector = torch.randn(2, 2, *GRID, generator=generator, dtype=torch.float64)

    torch.testing.assert_close(
        stencil.divergence(vector), _divergence(stencil.lattice, vector, wrap)
    )


def test_the_face_layer_of_an_open_axis_has_half_the_slope_of_a_ramp() -> None:
    """The stencil reads the edge cell again past an open face, so a ramp has its full
    slope inside the grid and half of it on the two face layers."""
    stencil = _stencil(frozenset({1}))
    slope = 0.01
    ramp = slope * (torch.arange(GRID[0], dtype=torch.float64) + 0.5)
    field = ramp.reshape(1, 1, GRID[0], 1).expand(1, 1, *GRID).clone()

    along_x = stencil.gradient(field)[0, 0, :, 0]

    torch.testing.assert_close(along_x[1:-1], torch.full_like(along_x[1:-1], slope))
    torch.testing.assert_close(along_x[[0, -1]], torch.full((2,), slope / 2).double())


def test_a_neumann_face_leaves_the_derivative_of_a_derived_field_alone() -> None:
    """
    The condition rewrites the pulls of the stream.

    The derivative on its face layer is the stencil's, the same as at an open face of
    another kind.
    """
    solver = lbm_solver(
        solver_for(
            "testing/minimal",
            "+case.boundary_conditions={Periodic: {axes: [y]}, "
            "x: {low: {type: neuman}, high: {type: neuman}}}",
        )
    )
    grid = tuple(solver.context.layout.local_grid)
    generator = torch.Generator().manual_seed(2)
    field = torch.randn(1, 2, *grid, generator=generator, dtype=torch.float64)
    stencil = LatticeStencil(solver.context.layout, solver.lattice, frozenset({1}))

    assert solver.transport.periodic_axes == frozenset({1})
    got = solver.partials(field)
    want = stencil.partials(field)

    for i, j in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        torch.testing.assert_close(got(i, j), want(i, j))


def test_the_cells_before_and_after_repeat_the_edge_cell_on_an_open_axis() -> None:
    stencil = _stencil(frozenset({1}))
    generator = torch.Generator().manual_seed(3)
    field = torch.randn(1, 1, *GRID, generator=generator, dtype=torch.float64)

    before, after = stencil.neighbours(field, 0)

    torch.testing.assert_close(before[..., 0, :], field[..., 0, :])
    torch.testing.assert_close(before[..., 1:, :], field[..., :-1, :])
    torch.testing.assert_close(after[..., -1, :], field[..., -1, :])
    torch.testing.assert_close(after[..., :-1, :], field[..., 1:, :])


@pytest.mark.parametrize(
    ("wrap", "cell_below_the_first"),
    [(frozenset({1}), GRID[1] - 1), (frozenset(), 0)],
    ids=["wraps", "open"],
)
def test_a_decomposed_grid_wraps_only_the_unsharded_axes_that_the_case_wraps(
    wrap: frozenset[int], cell_below_the_first: int
) -> None:
    """The first cell along an unsharded axis reads the last cell when the axis wraps
    and its own cell when it is open, on a grid that a decomposition cuts along the
    other axis."""
    layout = sharded_domain(GRID, mesh_shape=(2, 1), halo_width=(1, 0), periodic=False)
    lattice = lbm_solver(solver_for("testing/minimal")).lattice
    stencil = LatticeStencil(layout, lattice, wrap)
    field = torch.zeros(1, 1, *layout.local_grid)
    link = lattice.integer_links.tolist().index([0, -1])

    tables = stencil.shift_indices(field)

    assert int(tables[1][link, 0, 0]) == cell_below_the_first


def _wall_block() -> torch.Tensor:
    solid = torch.zeros(GRID, dtype=torch.bool)
    solid[3:5, 6:9] = True
    solid[0, 2] = True
    return solid


@pytest.mark.parametrize("wrap", WRAPS, ids=lambda w: f"wraps_{sorted(w)}")
def test_a_cell_of_a_wall_is_replaced_by_the_cell_that_reads_it(
    wrap: frozenset[int],
) -> None:
    """Before and after a cell, a solid neighbour is the reading cell itself."""
    stencil = _stencil(wrap)
    solid = _wall_block()
    generator = torch.Generator().manual_seed(4)
    field = torch.randn(1, 3, *GRID, generator=generator, dtype=torch.float64)

    for axis in (0, 1):
        plain_before, plain_after = stencil.neighbours(field, axis)
        before, after = stencil.neighbours(field, axis, solid=solid)

        next_solid = torch.roll(solid, -1, axis) if axis in wrap else solid.clone()
        previous_solid = torch.roll(solid, 1, axis) if axis in wrap else solid.clone()
        if axis not in wrap:
            next_solid = torch.cat(
                (
                    solid.narrow(axis, 1, GRID[axis] - 1),
                    solid.narrow(axis, GRID[axis] - 1, 1),
                ),
                dim=axis,
            )
            previous_solid = torch.cat(
                (solid.narrow(axis, 0, 1), solid.narrow(axis, 0, GRID[axis] - 1)),
                dim=axis,
            )
        torch.testing.assert_close(after, torch.where(next_solid, field, plain_after))
        torch.testing.assert_close(
            before, torch.where(previous_solid, field, plain_before)
        )


def test_a_grid_with_no_wall_differences_as_it_did_with_no_mask() -> None:
    stencil = _stencil(frozenset({1}))
    solid = torch.zeros(GRID, dtype=torch.bool)
    generator = torch.Generator().manual_seed(5)
    field = torch.randn(1, 1, *GRID, generator=generator, dtype=torch.float64)

    torch.testing.assert_close(stencil.gradient(field, solid), stencil.gradient(field))
    torch.testing.assert_close(
        stencil.axis_derivative(field, 0, solid=solid),
        stencil.axis_derivative(field, 0),
    )


def test_the_tables_of_a_wall_are_kept_for_the_mask_that_built_them() -> None:
    stencil = _stencil(frozenset({1}))
    field = torch.zeros(1, 1, *GRID, dtype=torch.float64)
    solid = _wall_block()

    first = stencil.shift_indices(field, solid)

    assert stencil.shift_indices(field, solid) is first
    assert stencil.shift_indices(field, solid.clone()) is not first
    assert stencil.shift_indices(field) is stencil.shift_indices(field)


def test_a_wall_elsewhere_leaves_the_ghost_of_an_open_face_as_it_was() -> None:
    """The five-point derivative of a quadratic is exact at the cells of an open face on
    the rows that no wall touches, with a wall on the grid."""
    n = 12
    stencil = _stencil(frozenset({1}))
    x = torch.arange(n, dtype=torch.float64)
    profile = (0.3 - 0.8 * x + 0.05 * x**2).view(1, 1, n, 1).expand(1, 1, n, 8).clone()
    exact = (-0.8 + 0.1 * x).view(1, n, 1).expand(1, n, 8)
    solid = torch.zeros(n, 8, dtype=torch.bool)
    solid[4:7, 6:8] = True

    got = stencil.axis_derivative(
        profile,
        0,
        weights=derivative_weights(5, TAN_HALF_SYMBOL),
        degree=2,
        solid=solid,
    )[:, 0]

    torch.testing.assert_close(got[:, :, :4], exact[:, :, :4], rtol=0, atol=1e-12)


def test_a_difference_across_a_cut_axis_is_refused() -> None:
    layout = sharded_domain(GRID, mesh_shape=(2, 1), halo_width=(1, 0), periodic=False)
    lattice = lbm_solver(solver_for("testing/minimal")).lattice
    stencil = LatticeStencil(layout, lattice, frozenset({1}))
    field = torch.zeros(1, 1, *layout.local_grid, dtype=torch.float64)

    with pytest.raises(NotImplementedError, match="cut by a decomposition"):
        stencil.axis_derivative(field, 0)
    stencil.axis_derivative(field, 1)


def test_a_wall_mirror_needs_a_grid_that_is_not_decomposed() -> None:
    layout = sharded_domain(GRID, mesh_shape=(2, 1), halo_width=(1, 0), periodic=False)
    lattice = lbm_solver(solver_for("testing/minimal")).lattice
    stencil = LatticeStencil(layout, lattice, frozenset({1}))
    field = torch.zeros(1, 1, *layout.local_grid, dtype=torch.float64)

    with pytest.raises(NotImplementedError, match="not decomposed"):
        stencil.shift_indices(field, torch.zeros(layout.local_grid, dtype=torch.bool))
