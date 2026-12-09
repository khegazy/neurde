# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/runtime/distributed/layout.py`: a rank's view of the decomposition, and how it
prints.

Layouts are the real ones `build_domain_decomposition` makes for the rank of a mesh
(`tests.support.contexts.sharded_domain`); the face-ownership rule is pinned over every
rank of any mesh.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given
from neurde.config.components.domain_decomposition import DomainDecompositionConfig
from neurde.runtime.distributed.domain import build_domain_decomposition
from neurde.runtime.distributed.layout import DomainDecomposition
from neurde.runtime.distributed.process import make_process_config
from tests.support import strategies as st_k
from tests.support.contexts import sharded_domain


def test_an_undecomposed_layout_owns_every_face() -> None:
    domain = DomainDecomposition.disabled(global_grid=(8, 8))

    assert domain.owns_global_boundary(0, 0, n_spatial_dims=2)
    assert domain.owns_global_boundary(0, 1, n_spatial_dims=2)


@pytest.mark.property
@given(tiling=st_k.dd_tilings())
def test_every_global_face_is_owned_by_the_ranks_on_that_edge_of_the_mesh(
    tiling: st_k.DDTiling,
) -> None:
    """A face is owned by the ranks at the mesh edge, so ``world / mesh[axis]`` of
    them."""
    domains = [
        sharded_domain(
            tiling.global_grid,
            mesh_shape=tiling.mesh_shape,
            halo_width=1,
            periodic=tiling.periodic,
            rank=rank,
        )
        for rank in range(tiling.world_size)
    ]
    for axis, cuts in enumerate(tiling.mesh_shape):
        for bnd in (0, 1):
            owners = [
                domain
                for domain in domains
                if domain.owns_global_boundary(
                    axis, bnd, n_spatial_dims=len(tiling.mesh_shape)
                )
            ]
            assert len(owners) == tiling.world_size // cuts


def printed_by_the_build(
    capsys: pytest.CaptureFixture[str],
    *,
    rank: int,
    world_size: int,
    print_topology: bool,
) -> str:
    """What ``build_domain_decomposition`` prints for *rank* of a mesh of
    *world_size*."""
    build_domain_decomposition(
        [10, 8],
        make_process_config(
            device=torch.device("cpu"),
            rank=rank,
            world_size=world_size,
            is_distributed=world_size > 1,
            is_master=rank == 0,
        ),
        DomainDecompositionConfig(
            enabled=world_size > 1,
            mesh_shape=[world_size, 1] if world_size > 1 else None,
            halo_width=1,
            print_topology=print_topology,
        ),
    )
    return capsys.readouterr().out


def test_the_master_prints_its_slice_of_the_mesh_when_asked(
    capsys: pytest.CaptureFixture[str],
) -> None:
    printed = printed_by_the_build(capsys, rank=0, world_size=2, print_topology=True)

    assert "mesh=[2, 1]" in printed
    assert "rank=0/2" in printed


def test_a_rank_that_is_not_the_master_and_a_build_not_asked_to_print_say_nothing(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert not printed_by_the_build(capsys, rank=1, world_size=2, print_topology=True)
    assert not printed_by_the_build(capsys, rank=0, world_size=2, print_topology=False)


def test_a_build_with_no_decomposition_says_so_when_asked(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        printed_by_the_build(capsys, rank=0, world_size=1, print_topology=True)
        == "DD disabled\n"
    )


def test_a_pose_in_global_cells_is_measured_from_the_start_of_the_rank_s_brick() -> (
    None
):
    domain = sharded_domain((8, 8), mesh_shape=(2, 1), rank=1)

    local = domain.to_local_pose({"x": 6.0, "y": 3.0, "note": 1.5})

    assert domain.global_start == (4, 0)
    assert local == {"x": 2.0, "y": 3.0, "note": 1.5}


def test_a_pose_on_an_undecomposed_grid_is_already_local() -> None:
    pose = {"x": 6.0, "y": 3.0}

    assert DomainDecomposition.disabled(global_grid=(8, 8)).to_local_pose(pose) is pose


def test_the_layout_key_tells_a_decomposed_brick_from_the_whole_grid() -> None:
    whole = DomainDecomposition.disabled(global_grid=(8, 8))
    left = sharded_domain((8, 8), mesh_shape=(2, 1), rank=0)
    right = sharded_domain((8, 8), mesh_shape=(2, 1), rank=1)

    assert whole.layout_key == ("off",)
    assert left.layout_key == ("on", (0, 0), (8, 8), (4, 8))
    assert right.layout_key == ("on", (4, 0), (8, 8), (4, 8))


def test_a_halo_narrower_than_a_sharded_axis_needs_is_refused_by_name() -> None:
    domain = sharded_domain((8, 8), mesh_shape=(2, 1), halo_width=1, rank=0)

    domain.require_halo(1, subject="a stencil", reason="")
    with pytest.raises(
        ValueError, match=r"a stencil under .* halo_width >= 2 .*axis 0"
    ):
        domain.require_halo(2, subject="a stencil", reason="It reaches two cells.")


def test_a_halo_on_an_axis_that_is_not_sharded_is_not_asked_for() -> None:
    domain = sharded_domain((8, 8), mesh_shape=(2, 1), halo_width=1, rank=0)

    assert domain.halo_widths == (1, 0)
    domain.require_halo(1, subject="a stencil", reason="")


def test_no_halo_is_asked_for_a_decomposition_that_does_not_exist() -> None:
    asked = DomainDecomposition.disabled(global_grid=(8, 8)).require_halo(
        3, subject="a stencil", reason=""
    )

    assert asked is None


def test_a_halo_requirement_below_one_cell_is_a_mistake() -> None:
    with pytest.raises(ValueError, match="min_halo must be >= 1"):
        DomainDecomposition.disabled(global_grid=(8,)).require_halo(
            0, subject="a stencil", reason=""
        )
