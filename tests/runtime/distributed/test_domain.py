# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/runtime/distributed/domain.py`: cutting a grid into rank bricks, and exchanging
the halos between them.

The partition is pinned as a property over any grid and mesh: the owned windows tile the
grid exactly once, neighbours are symmetric, slicing a global field per rank and putting
the slices back reproduces it. The halo exchange runs for real on the one-rank layout
(`tests.support.contexts.halo_domain`): there is no peer, so the halo is filled by the
periodic wrap or the edge copy, which is the code a rank with no neighbour on a side runs.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from hypothesis import given
from neurde.config.components.domain_decomposition import DomainDecompositionConfig
from neurde.lattice.dd_indices import build_dd_streaming_source_indices
from neurde.runtime.distributed.domain import (
    build_domain_decomposition,
    infer_mesh_shape,
    owned_cell_slices,
    slice_collection_to_local_domain,
    slice_tensor_to_local_domain,
)
from neurde.runtime.distributed.halo import exchange_halo
from neurde.runtime.distributed.layout import DomainDecomposition
from neurde.runtime.distributed.process import make_process_config
from neurde.simulation.access import kinetic_solver_of
from tests.support import strategies as st_k
from tests.support.assertions import present
from tests.support.cases import compose_case
from tests.support.contexts import halo_domain, sharded_domain, tensor_leaves
from tests.support.externals import single_rank_process_group
from tests.support.fields import initial_fields
from tests.support.physics import lattice
from tests.support.solvers import fresh_solver_for, solver_for


def _domains(
    tiling: st_k.DDTiling, *, halo_width: int = 1
) -> list[DomainDecomposition]:
    return [
        sharded_domain(
            tiling.global_grid,
            mesh_shape=tiling.mesh_shape,
            halo_width=halo_width,
            periodic=tiling.periodic,
            rank=rank,
        )
        for rank in range(tiling.world_size)
    ]


def test_a_multi_rank_job_without_domain_decomposition_is_refused() -> None:
    with pytest.raises(ValueError, match="requires domain_decomposition.enabled=true"):
        build_domain_decomposition(
            global_grid=[16, 16],
            process_config=make_process_config(
                rank=0, world_size=2, device=torch.device("cpu")
            ),
            decomposition_config=DomainDecompositionConfig(enabled=False),
        )


def test_a_single_rank_job_gets_the_undecomposed_stub() -> None:
    domain = build_domain_decomposition(
        global_grid=[16, 8],
        process_config=make_process_config(
            rank=0, world_size=1, device=torch.device("cpu")
        ),
        decomposition_config=DomainDecompositionConfig(enabled=False),
    )

    assert domain.enabled is False
    assert domain.local_grid == (16, 8)
    assert domain.world_size == 1


def test_the_last_rank_of_a_two_by_two_mesh_owns_the_far_corner() -> None:
    domain = sharded_domain(
        (10, 8), mesh_shape=(2, 2), halo_width=1, periodic=False, rank=3
    )

    assert domain.mesh_coords == (1, 1)
    assert domain.local_grid == (5, 4)
    assert domain.global_start == (5, 4)
    assert domain.global_end == (10, 8)
    assert set(domain.sharded_axes) == {0, 1}


@pytest.mark.property
@given(tiling=st_k.dd_tilings())
def test_the_owned_cells_of_all_ranks_tile_the_global_grid_exactly_once(
    tiling: st_k.DDTiling,
) -> None:
    covered = torch.zeros(tiling.global_grid, dtype=torch.int64)
    for domain in _domains(tiling):
        padded = tuple(
            n + 2 * halo for n, halo in zip(domain.local_grid, domain.halo_widths)
        )
        owned = torch.ones(padded, dtype=torch.int64)[
            owned_cell_slices(domain, len(padded))
        ]
        assert tuple(owned.shape) == domain.local_grid
        covered[domain.spatial_slice] += owned
    assert bool((covered == 1).all())


@pytest.mark.property
@given(tiling=st_k.dd_tilings())
def test_a_ranks_neighbour_has_that_rank_as_its_neighbour_on_the_other_side(
    tiling: st_k.DDTiling,
) -> None:
    domains = _domains(tiling)
    for axis, cuts in enumerate(tiling.mesh_shape):
        for domain in domains:
            neighbours = domain.axis_neighbors[axis]
            if neighbours.plus is not None:
                assert (
                    domains[neighbours.plus].axis_neighbors[axis].minus == domain.rank
                )
            if neighbours.minus is not None:
                assert (
                    domains[neighbours.minus].axis_neighbors[axis].plus == domain.rank
                )
            if tiling.periodic and cuts > 1:
                assert neighbours.plus is not None
                assert neighbours.minus is not None
            if not tiling.periodic and cuts > 1:
                at_edge = (
                    domain.mesh_coords[axis] == 0,
                    domain.mesh_coords[axis] == cuts - 1,
                )
                assert (neighbours.minus is None, neighbours.plus is None) == at_edge


@pytest.mark.property
@given(tiling=st_k.dd_tilings())
def test_slicing_a_global_field_per_rank_and_putting_the_slices_back_reproduces_it(
    tiling: st_k.DDTiling,
) -> None:
    field = torch.arange(2 * 3 * torch.Size(tiling.global_grid).numel()).reshape(
        2, 3, *tiling.global_grid
    )
    rebuilt = torch.zeros_like(field)
    for domain in _domains(tiling):
        local = slice_tensor_to_local_domain(
            field, domain, spatial_dims=len(tiling.global_grid)
        )
        assert tuple(local.shape[2:]) == domain.local_grid
        rebuilt[(..., *domain.spatial_slice)] = local
    assert torch.equal(rebuilt, field)


@pytest.mark.parametrize(
    ("periodic", "padded"),
    [
        pytest.param(False, [0.0, 0.0, 1.0, 2.0, 2.0], id="open_box_copies_the_edges"),
        pytest.param(True, [2.0, 0.0, 1.0, 2.0, 0.0], id="periodic_box_wraps_around"),
    ],
)
def test_a_one_rank_halo_is_the_edge_copy_or_the_wrap(
    periodic: bool, padded: list[float]
) -> None:
    field = torch.tensor([[[0.0, 1.0, 2.0]]])

    result = exchange_halo(field, halo_domain((3,), halo_width=(1,), periodic=periodic))

    assert torch.equal(result, torch.tensor([[padded]]))


def test_a_two_dimensional_periodic_halo_fills_the_corners_by_sequential_faces() -> (
    None
):
    """The single-allocation multi-axis path must match a face wrap of a wrapped
    face."""
    field = torch.arange(16, dtype=torch.float64).reshape(1, 1, 4, 4)

    padded = exchange_halo(field, halo_domain((4, 4), halo_width=(1, 1), periodic=True))

    assert padded.shape == (1, 1, 6, 6)
    assert torch.equal(padded[:, :, 1:5, 1:5], field)
    assert torch.equal(padded[:, :, 0, 1:5], field[:, :, -1, :])
    assert torch.equal(padded[:, :, -1, 1:5], field[:, :, 0, :])
    assert torch.equal(padded[:, :, 1:5, 0], field[:, :, :, -1])
    assert torch.equal(padded[:, :, 1:5, -1], field[:, :, :, 0])
    assert padded[0, 0, 0, 0] == field[0, 0, -1, -1]
    assert padded[0, 0, 0, -1] == field[0, 0, -1, 0]
    assert padded[0, 0, -1, 0] == field[0, 0, 0, -1]
    assert padded[0, 0, -1, -1] == field[0, 0, 0, 0]


@pytest.mark.property
@given(tile=st_k.halo_tiles())
def test_the_plus_and_minus_stencils_reach_into_opposite_halo_bands(
    tile: st_k.HaloTile,
) -> None:
    """On a halo-padded brick the plus stencil reads past the high edge, the minus past
    the low."""
    arguments: dict[str, Any] = {
        "batch_size": 1,
        "lattice_units": lattice("D2Q9").integer_links,
        "device": torch.device("cpu"),
        "local_grid": [tile.width, 4],
        "halo_widths": [tile.halo, tile.halo],
        "sharded_axes": [0, 1],
    }
    _, plus = build_dd_streaming_source_indices(**arguments, sign=1)
    _, minus = build_dd_streaming_source_indices(**arguments, sign=-1)

    padded_width = tile.width + 2 * tile.halo
    assert int(plus[0].min()) >= 0
    assert int(plus[0].max()) == tile.width + tile.halo
    assert int(plus[0].max()) <= padded_width - 1
    assert int(minus[0].min()) == tile.halo - 1
    assert int(minus[0].max()) <= padded_width - 1


@pytest.mark.parametrize(
    ("case", "overrides", "global_grid", "mesh_shapes"),
    [
        pytest.param(
            "homogeneous_isotropic_turbulence/Re-50k_Ma-1en1",
            (
                "++case.equilibrium_closure.F=polynomial",
                "collision@case.collision=bgk",
                "++case.collision.stabilizer=null",
            ),
            (8, 8),
            [(2, 1), (1, 2), (2, 2)],
            id="weakly_compressible_fluid",
        ),
        pytest.param(
            "mhd/orszag_tang_vortex_test",
            ("case.physics.parameters.prandtl_m=2.0",),
            (8, 8),
            [(2, 1), (1, 2), (2, 2)],
            id="mhd",
        ),
        pytest.param("sod/lbm_1d", (), (16,), [(2,)], id="compressible"),
    ],
)
def test_the_derived_scales_do_not_depend_on_how_the_grid_is_cut(
    case: str,
    overrides: tuple[str, ...],
    global_grid: tuple[int, ...],
    mesh_shapes: list[tuple[int, ...]],
) -> None:
    """
    Viscosity, tau and the convective time describe the whole flow.

    Deriving them from a rank's brick would give every rank a different relaxation time,
    and the decomposed run would not solve the configured physics.
    """
    grid = (
        f"case.discretization.spatial.grid={list(global_grid)}",
        "case.discretization.temporal.grid=2",
    )
    reference = fresh_solver_for(case, *grid, *overrides)
    assert kinetic_solver_of(reference).convection_time_ref is not None
    expected = tensor_leaves(kinetic_solver_of(reference).physics.physics_parameters)

    with single_rank_process_group():
        for mesh_shape in mesh_shapes:
            domain = sharded_domain(
                global_grid, mesh_shape=mesh_shape, halo_width=1, periodic=True
            )
            assert domain.local_grid != global_grid, "the mesh must split the grid"
            sharded = fresh_solver_for(case, *grid, *overrides, domain=domain)

            observed = tensor_leaves(
                kinetic_solver_of(sharded).physics.physics_parameters
            )
            assert observed.keys() == expected.keys()
            for name, value in expected.items():
                assert torch.equal(observed[name], value), (
                    f"{name} changed with mesh {mesh_shape}"
                )
            assert torch.equal(
                torch.as_tensor(
                    present(kinetic_solver_of(sharded).convection_time_ref)
                ),
                torch.as_tensor(
                    present(kinetic_solver_of(reference).convection_time_ref)
                ),
            )
            assert sharded.context.grid.counts == global_grid


def test_a_carriers_partitions_are_sliced_to_the_ranks_window_and_tile_the_grid() -> (
    None
):
    """A carrier partition is a mapping but not a dict, and `slice_collection_to_local_
    domain` recursed only into dicts, so the global initial condition of a decomposed
    run came back from it whole."""
    run_cfg = compose_case("testing/finite_volume_2d_uniform")
    fields = initial_fields(run_cfg, solver_for("testing/finite_volume_2d_uniform"))
    grid = tuple(run_cfg.case.discretization.spatial.grid or ())
    density = fields.observables["density"]
    label = next(iter(fields.dists))
    populations = fields.dists[label]
    assert tuple(density.shape[-2:]) == grid
    rebuilt_density = torch.zeros_like(density)
    rebuilt_populations = torch.zeros_like(populations)

    for rank in range(2):
        domain = sharded_domain(grid, mesh_shape=(2, 1), rank=rank)
        observables = slice_collection_to_local_domain(
            fields.observables, domain, len(grid)
        )
        dists = slice_collection_to_local_domain(fields.dists, domain, len(grid))
        assert tuple(observables["density"].shape[-2:]) == domain.local_grid
        assert tuple(dists[label].shape[-2:]) == domain.local_grid
        rebuilt_density[(..., *domain.spatial_slice)] = observables["density"]
        rebuilt_populations[(..., *domain.spatial_slice)] = dists[label]

    assert torch.equal(rebuilt_density, density)
    assert torch.equal(rebuilt_populations, populations)


@pytest.mark.parametrize(
    ("grid", "world_size", "mesh"),
    [
        ([100, 10], 4, [4, 1]),
        ([16, 16], 4, [2, 2]),
        ([8, 128], 8, [1, 8]),
        ([64, 64, 64], 6, [3, 2, 1]),
        ([5, 5], 1, [1, 1]),
    ],
)
def test_the_mesh_puts_each_prime_factor_on_the_axis_with_the_most_cells_left(
    grid: list[int], world_size: int, mesh: list[int]
) -> None:
    assert infer_mesh_shape(grid, world_size) == mesh
