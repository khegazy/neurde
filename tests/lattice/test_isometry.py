# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The isometries of a periodic box and the laws fields move by:
`neurde/lattice/isometry.py`.

Every check relates two things the code computes independently, so a wrong law (a sign,
an axis, a permutation direction) cannot satisfy both: a population's momentum against the
vector law, a finite-difference curl against the axial law.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given
from neurde.lattice.isometry import Isometry, Law
from tests.support import strategies as st_k
from tests.support.physics import lattice

EXTENT = 6


def _nodes(name: str) -> torch.Tensor:
    return torch.tensor(lattice(name).spec.nodes, dtype=torch.float64)


def _curl(u: torch.Tensor) -> torch.Tensor:
    """The curl of a periodic ``(D, *spatial)`` vector field by central differences: the
    out-of-plane component in 2-D, the three components in 3-D."""

    def d(field: torch.Tensor, axis: int) -> torch.Tensor:
        return (field.roll(-1, dims=axis) - field.roll(1, dims=axis)) / 2

    if u.shape[0] == 2:
        return (d(u[1], 0) - d(u[0], 1)).unsqueeze(0)
    return torch.stack(
        [d(u[2], 1) - d(u[1], 2), d(u[0], 2) - d(u[2], 0), d(u[1], 0) - d(u[0], 1)]
    )


@pytest.mark.property
@given(move=st_k.population_moves())
def test_a_moved_population_has_the_moved_momentum(move: st_k.PopulationMove) -> None:
    """The momentum of a population moved by its law is the momentum moved by the vector
    law, so the channel permutation and the component law are one isometry."""
    nodes = _nodes(move.lattice)
    rank = nodes.shape[1]
    generator = torch.Generator().manual_seed(move.seed)
    f = torch.rand((nodes.shape[0], *(EXTENT,) * rank), generator=generator).double()

    def momentum(population: torch.Tensor) -> torch.Tensor:
        return torch.einsum("q...,qd->d...", population, nodes)

    moved = move.isometry.move(f, Law.POPULATION, nodes=nodes)

    torch.testing.assert_close(
        momentum(moved), move.isometry.move(momentum(f), Law.VECTOR)
    )
    torch.testing.assert_close(
        moved.sum(dim=0), move.isometry.move(f.sum(dim=0, keepdim=True), Law.SCALAR)[0]
    )


@pytest.mark.property
@given(iso=st_k.isometries(rank=2), seed=st_k.seeds())
def test_the_curl_of_a_moved_vector_field_is_the_axial_law_of_its_curl_in_2d(
    iso: Isometry, seed: int
) -> None:
    """A vorticity is a pseudoscalar: it keeps its sign under a rotation and flips under
    a mirror, which is the determinant of the isometry."""
    u = torch.randn(2, EXTENT, EXTENT, generator=torch.Generator().manual_seed(seed))

    torch.testing.assert_close(
        _curl(iso.move(u.double(), Law.VECTOR)), iso.move(_curl(u.double()), Law.AXIAL)
    )


@pytest.mark.property
@given(iso=st_k.isometries(rank=3), seed=st_k.seeds())
def test_the_curl_of_a_moved_vector_field_is_the_axial_law_of_its_curl_in_3d(
    iso: Isometry, seed: int
) -> None:
    """In 3-D a vorticity is an axial vector: its components rotate with the axes and
    the determinant multiplies them."""
    u = torch.randn(3, *(EXTENT,) * 3, generator=torch.Generator().manual_seed(seed))

    torch.testing.assert_close(
        _curl(iso.move(u.double(), Law.VECTOR)), iso.move(_curl(u.double()), Law.AXIAL)
    )


@pytest.mark.property
@given(iso=st_k.isometries(rank=3))
def test_the_determinant_is_that_of_the_signed_permutation_matrix(
    iso: Isometry,
) -> None:
    matrix = torch.zeros(3, 3, dtype=torch.float64)
    for k, (axis, sign) in enumerate(zip(iso.axes, iso.signs, strict=True)):
        matrix[k, axis] = sign

    assert iso.determinant == round(float(torch.linalg.det(matrix)))


def test_a_shift_rolls_a_scalar_and_leaves_a_vector_law_to_the_components() -> None:
    x = torch.arange(6.0).reshape(1, 6, 1).expand(1, 6, 2).clone()
    shift = Isometry((0, 1), (1, 1), (2, 0))

    torch.testing.assert_close(shift.move(x, Law.SCALAR), x.roll(2, dims=1))
    assert Isometry((0, 1), (1, 1), (0, 0)).is_identity
    assert not shift.is_identity


def test_a_shifted_velocity_set_has_no_population_permutation() -> None:
    """A mirror of the shifted set ``c + s`` is ``-c - s``, which is not a node."""
    shifted = lattice("D2Q9", shifts=[0.1, 0.0]).velocities.double()

    with pytest.raises(ValueError, match="not mapped onto itself"):
        Isometry((0, 1), (-1, 1), (0, 0)).population_permutation(shifted)


def test_a_population_needs_the_nodes_of_its_set() -> None:
    with pytest.raises(ValueError, match="needs the nodes"):
        Isometry((0, 1), (1, 1), (0, 0)).move(torch.zeros(9, 4, 4), Law.POPULATION)


def test_the_point_group_is_every_signed_permutation_with_the_identity_first() -> None:
    group = Isometry.point_group(3)

    assert len(group) == 48
    assert group[0].is_identity
    assert len({(g.axes, g.signs) for g in group}) == 48


def test_a_shifted_set_is_carried_onto_itself_only_by_what_fixes_the_shift() -> None:
    shifted = lattice("D2Q9", shifts=[0.1, 0.0]).velocities.double()

    assert Isometry((0, 1), (1, -1), (0, 0)).maps_onto(shifted)
    assert not Isometry((0, 1), (-1, 1), (0, 0)).maps_onto(shifted)
    assert not Isometry((1, 0), (1, 1), (0, 0)).maps_onto(shifted)
