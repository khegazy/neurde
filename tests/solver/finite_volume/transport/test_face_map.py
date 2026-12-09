# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""A cell map built from the faces of the sweeps of a step
(`neurde/solver/finite_volume/transport/face_map.py`): a cell takes the faces before and after it,
and the sweeps combine by the sum or the largest."""

from __future__ import annotations

import pytest
import torch
from neurde.fields import Fields
from neurde.solver.finite_volume.transport.face_map import FaceMap

N = 6


def faces_along_x(*marked: tuple[int, int]) -> torch.Tensor:
    """Face values ``(1, 1, N, N + 1)``: 3 at the first ``(row, face)`` and 5 at the
    second."""
    faces = torch.zeros((1, 1, N, N + 1), dtype=torch.int32)
    for (row, face), value in zip(marked, (3, 5), strict=False):
        faces[0, 0, row, face] = value
    return faces


def test_a_summed_map_gives_a_cell_the_two_faces_around_it() -> None:
    face_map = FaceMap("m", owner="Owner", combine="sum")
    face_map.add(faces_along_x((2, 3), (2, 4)).bool(), normal_dim=-1)

    assert face_map.cells is not None
    assert face_map.cells.dtype == torch.int32
    assert face_map.cells[0, 0, 2].tolist() == [0, 0, 1, 2, 1, 0]
    assert int(face_map.cells.sum()) == 4


def test_a_largest_map_gives_a_cell_the_larger_of_its_faces() -> None:
    face_map = FaceMap("m", owner="Owner", combine="max")
    face_map.add(faces_along_x((2, 3), (2, 4)), normal_dim=-1)

    assert face_map.cells is not None
    assert face_map.cells[0, 0, 2].tolist() == [0, 0, 3, 5, 5, 0]


@pytest.mark.parametrize(("combine", "expected"), [("sum", 8), ("max", 5)])
def test_the_sweeps_of_a_step_combine_the_way_the_faces_do(
    combine: str, expected: int
) -> None:
    """One sweep along x and one along y over the same cell: the sum adds them and the
    largest keeps the larger."""
    face_map = FaceMap("m", owner="Owner", combine=combine)  # ty: ignore[invalid-argument-type]
    along_x = torch.zeros((1, 1, N, N + 1), dtype=torch.int32)
    along_x[0, 0, 2, 3] = 3
    along_y = torch.zeros((1, 1, N + 1, N), dtype=torch.int32)
    along_y[0, 0, 2, 3] = 5

    face_map.add(along_x, normal_dim=-1)
    face_map.add(along_y, normal_dim=-2)

    assert face_map.cells is not None
    assert face_map.cells[0, 0, 2, 3].item() == expected


def test_a_solid_cell_has_no_map_and_a_new_step_starts_from_none() -> None:
    face_map = FaceMap("m", owner="Owner", combine="sum")
    solid = torch.zeros((1, 1, N, N), dtype=torch.bool)
    solid[0, 0, 2, 3] = True

    face_map.add(faces_along_x((2, 3)).bool(), normal_dim=-1, solid=solid)

    assert face_map.cells is not None
    assert face_map.cells[0, 0, 2].tolist() == [0, 0, 1, 0, 0, 0]
    face_map.begin()
    assert face_map.cells is None


def test_a_map_publishes_its_cells_when_kept_and_zeros_for_a_step_without_a_sweep() -> (
    None
):
    face_map = FaceMap("m", owner="Owner", combine="sum")
    like = torch.zeros((1, 1, N, N))
    fields = Fields.ephemeral()

    face_map.publish(fields, like=like)
    assert "m" not in fields.mesoscopic

    face_map.store_cell_maps = True
    face_map.publish(fields, like=like)
    assert fields.mesoscopic["m"].shape == like.shape
    assert not bool(fields.mesoscopic["m"].any())

    face_map.add(faces_along_x((2, 3)).bool(), normal_dim=-1)
    face_map.publish(fields, like=like)
    assert int(fields.mesoscopic["m"].sum()) == 2
    assert face_map.cell_map_variable(record=False).owner == "Owner"
