# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Domain-face identity (`...boundaries.domain_face`): the LBM ``(dim, bnd)`` pair, the
shared face spec, and which faces a rank of a decomposed grid owns."""

from __future__ import annotations

from dataclasses import replace

import pytest
from neurde.config.common.boundary_conditions import FaceSpec
from neurde.solver.lbm.boundaries.domain.neuman import Neuman
from neurde.solver.lbm.boundaries.domain_face import (
    DomainFaceRef,
    face_overlays,
    face_spec_from_lbm,
    owned_domain_faces,
)
from tests.support.contexts import CPU64, sharded_domain
from tests.support.externals import single_rank_process_group
from tests.support.lbm import boundary_of, face_boundary_solver, lbm_solver


def test_face_spec_from_lbm_maps_low_and_high() -> None:
    low = face_spec_from_lbm(0, 0, 2)
    high = face_spec_from_lbm(1, 1, 2)
    ref = DomainFaceRef.from_lbm(0, 1, 2)

    assert low.axis == 0 and low.side == "low"
    assert high.axis == 1 and high.side == "high"
    assert ref.face.boundary_index == 1 and ref.dim_idx == -2 and ref.n_out == 1.0


@pytest.mark.parametrize(
    ("rank", "owned"),
    [
        pytest.param(0, 1, id="rank-at-the-global-low-face-owns-it"),
        pytest.param(1, 0, id="interior-rank-owns-nothing"),
    ],
)
def test_owned_domain_faces_follow_the_decomposition(rank: int, owned: int) -> None:
    with single_rank_process_group():
        solver = face_boundary_solver(
            "neuman",
            grid=(16, 8),
            side="low",
            domain=sharded_domain(
                [16, 8], mesh_shape=(2, 1), halo_width=(1, 0), periodic=False, rank=rank
            ),
        )
        faces = owned_domain_faces(boundary_of(solver, Neuman), lbm_solver(solver))

    assert len(faces) == owned
    for face in faces:
        assert face.face.axis == 0 and face.face.boundary_index == 0


def test_a_boundary_draws_a_strip_on_each_of_its_faces_in_its_own_style() -> None:
    neuman = Neuman.from_face_specs(
        2, [FaceSpec(axis=0, side="low"), FaceSpec(axis=1, side="high")], numeric=CPU64
    )

    layers = face_overlays(neuman, (4, 5))

    assert [layer.style.key for layer in layers] == [Neuman.DISPLAY.key] * 2
    assert all(not layer.style.fill_interior for layer in layers)
    low_x, high_y = (layer.mask for layer in layers)
    assert bool(low_x[0].all()) and int(low_x.sum()) == 5
    assert bool(high_y[:, -1].all()) and int(high_y.sum()) == 4


def test_a_face_strip_is_never_drawn_as_a_volume_even_in_a_volumetric_style() -> None:
    class Volumetric(Neuman):
        DISPLAY = replace(Neuman.DISPLAY, fill_interior=True)

    boundary = Volumetric.from_face_specs(
        2, [FaceSpec(axis=0, side="low")], numeric=CPU64
    )

    (layer,) = face_overlays(boundary, (4, 5))

    assert not layer.style.fill_interior
    assert layer.style.key == Neuman.DISPLAY.key
