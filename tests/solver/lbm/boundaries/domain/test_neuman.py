# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/solver/lbm/boundaries/domain/neuman.py`: the zero-gradient face, on a decomposed
domain.

On a rank whose face is a cut between two bricks, the face is not a physical boundary: the
streaming source indices there reach the neighbour's halo and must not be rewritten as if
the domain ended. The real streaming object of a built solver is given the layout of one
rank of a decomposed box (a real `DomainDecomposition`) and the real boundary rewrites its
source-index tables, or leaves them alone.
"""

from __future__ import annotations

import pytest
import torch
from neurde.config.common.boundary_conditions import FaceSpec
from neurde.solver.lbm.boundaries import Neuman
from neurde.solver.lbm.stream.fixed.standard import StandardStream
from tests.support.assertions import narrow
from tests.support.contexts import CPU64, sharded_domain
from tests.support.lbm import lbm_solver
from tests.support.solvers import fresh_solver_for

GRID = (12, 3)
MESH = (3, 1)


@pytest.mark.parametrize(
    ("rank", "face_is_rewritten"),
    [
        pytest.param(0, True, id="the_lowest_rank_owns_the_physical_face"),
        pytest.param(1, False, id="a_middle_rank_has_a_cut_there"),
    ],
)
def test_the_x_low_face_is_rewritten_only_where_it_is_the_physical_boundary(
    rank: int, face_is_rewritten: bool
) -> None:
    local = (GRID[0] // MESH[0], GRID[1])
    streaming = narrow(
        lbm_solver(
            fresh_solver_for(
                "testing/minimal", f"case.discretization.spatial.grid={list(local)}"
            )
        ).transport,
        StandardStream,
    )
    streaming.domain_decomposition = sharded_domain(
        GRID, mesh_shape=MESH, halo_width=1, periodic=False, rank=rank
    )
    before = tuple(
        table.clone() for tap in streaming.taps for table in tap.spatial_indices
    )
    neuman = Neuman.from_face_specs(2, [FaceSpec(axis=0, side="low")], numeric=CPU64)

    updated = neuman.spatial_update(list(local), streaming)

    unchanged = all(
        torch.equal(table, original)
        for table, original in zip(
            (table for tap in updated.taps for table in tap.spatial_indices),
            before,
            strict=True,
        )
    )
    assert unchanged is not face_is_rewritten


def test_neuman_from_face_specs() -> None:
    bc = Neuman.from_face_specs(
        2,
        (FaceSpec(axis=0, side="low"), FaceSpec(axis=1, side="high")),
        numeric=CPU64,
    )
    bc.create_mask((4, 4))
    assert bc.dimensions == [0, 1] and bc.boundaries == [0, 1]


def test_neuman_refuses_a_side_that_is_not_low_or_high() -> None:
    with pytest.raises(ValueError, match="0 or 1"):
        Neuman(N_spatial_dims=2, dimensions=[0], boundaries=[2], numeric=CPU64)
