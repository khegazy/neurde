# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The learned collision of one population: `neurde/solver/lbm/collisions/learned/relaxation.py`.

Each property is stated against an independent computation: equivariance against
`Isometry.move` (a field moved in space and in its channels), conservation against the
moments of the populations, and the size of the group against the nodes of the set.
"""

from __future__ import annotations

import pytest
import torch
from neurde.context.numeric import Numeric
from neurde.lattice.isometry import Isometry, Law
from neurde.solver.lbm.collisions.learned.relaxation import LearnedRelaxation
from tests.support.physics import lattice

NUMERIC = Numeric(dtype=torch.float64, device=torch.device("cpu"))


def _nodes(name: str = "D2Q9", shifts: list[float] | None = None) -> torch.Tensor:
    return lattice(name, shifts=shifts).velocities.double()


def _relaxation(
    nodes: torch.Tensor,
    *,
    conserve_momentum: bool = True,
    bias: bool = True,
    softmax: bool = False,
    correct: bool = True,
    symmetrize: bool = True,
) -> LearnedRelaxation:
    """A network with weights and biases that are not small, so nothing is zero by
    luck."""
    torch.manual_seed(0)
    module = LearnedRelaxation(
        nodes,
        numeric=NUMERIC,
        conserve_momentum=conserve_momentum,
        bias=bias,
        softmax=softmax,
        correct=correct,
        symmetrize=symmetrize,
    )
    with torch.no_grad():
        for p in module.parameters():
            p.add_(0.3 * torch.randn_like(p))
    return module


def _populations(n_nodes: int, extent: int = 3, batch: int = 2) -> torch.Tensor:
    torch.manual_seed(1)
    return 0.1 + torch.rand(batch, n_nodes, extent, extent, dtype=torch.float64)


@pytest.mark.parametrize("name", ["D2Q9", "D3Q27"])
def test_the_output_keeps_the_sum_and_the_momentum_of_the_input(name: str) -> None:
    nodes = _nodes(name)
    f = _populations(nodes.shape[0])
    f = f.unsqueeze(-1) if nodes.shape[1] == 3 else f

    out = _relaxation(nodes)(f)

    torch.testing.assert_close(out.sum(dim=1), f.sum(dim=1))
    momentum = lambda x: torch.einsum("bq...,qd->bd...", x, nodes)  # noqa: E731
    torch.testing.assert_close(momentum(out), momentum(f))


def test_a_population_that_does_not_conserve_momentum_keeps_only_the_sum() -> None:
    nodes = _nodes()
    f = _populations(9)

    out = _relaxation(nodes, conserve_momentum=False)(f)

    torch.testing.assert_close(out.sum(dim=1), f.sum(dim=1))
    momentum = lambda x: torch.einsum("bq...,qd->bd...", x, nodes)  # noqa: E731
    assert (momentum(out) - momentum(f)).abs().max() > 1e-3


def test_the_correction_is_the_smallest_change_that_restores_the_moments() -> None:
    """It lies in the span of the moments: nothing else of the output is touched."""
    nodes = _nodes()
    f = _populations(9)
    corrected = _relaxation(nodes, symmetrize=False)
    raw = _relaxation(nodes, symmetrize=False, correct=False)

    change = (corrected(f) - raw(f)).movedim(1, -1).reshape(-1, 9)

    fit = torch.linalg.lstsq(corrected.moments.T, change.T).solution
    torch.testing.assert_close(corrected.moments.T @ fit, change.T)
    assert change.abs().max() > 1e-3


@pytest.mark.parametrize("name", ["D2Q9", "D3Q27"])
def test_the_output_moves_with_the_input_under_every_symmetry_of_the_set(
    name: str,
) -> None:
    nodes = _nodes(name)
    f = _populations(nodes.shape[0])
    f = f.unsqueeze(-1) if nodes.shape[1] == 3 else f
    module = _relaxation(nodes)

    for iso in Isometry.point_group(nodes.shape[1]):
        moved = iso.move(f, Law.POPULATION, channel_dim=1, nodes=nodes)
        torch.testing.assert_close(
            module(moved),
            iso.move(module(f), Law.POPULATION, channel_dim=1, nodes=nodes),
        )


def test_a_network_that_is_not_averaged_is_not_equivariant() -> None:
    nodes = _nodes()
    f = _populations(9)
    module = _relaxation(nodes, symmetrize=False)
    mirror = Isometry((0, 1), (-1, 1), (0, 0))

    moved = module(mirror.move(f, Law.POPULATION, channel_dim=1, nodes=nodes))
    expected = mirror.move(module(f), Law.POPULATION, channel_dim=1, nodes=nodes)

    assert (moved - expected).abs().max() > 1e-3


@pytest.mark.parametrize(
    ("name", "shifts", "images"),
    [
        ("D2Q9", None, 8),
        ("D3Q27", None, 48),
        ("D2Q9", [0.1, 0.0], 2),
        ("D2Q9", [0.1, 0.1], 2),
        ("D2Q9", [0.1, 0.2], 1),
    ],
)
def test_the_group_is_what_fixes_the_shift(
    name: str, shifts: list[float] | None, images: int
) -> None:
    assert _relaxation(_nodes(name, shifts)).n_images == images


def test_the_output_on_a_shifted_set_moves_under_the_isometries_that_fix_the_shift() -> (
    None
):
    nodes = _nodes(shifts=[0.1, 0.0])
    f = _populations(9)
    module = _relaxation(nodes)
    mirror_y = Isometry((0, 1), (1, -1), (0, 0))

    torch.testing.assert_close(
        module(mirror_y.move(f, Law.POPULATION, channel_dim=1, nodes=nodes)),
        mirror_y.move(module(f), Law.POPULATION, channel_dim=1, nodes=nodes),
    )


def test_the_collision_is_homogeneous_of_degree_one() -> None:
    """Scaling every population scales the output: the density is divided out."""
    module = _relaxation(_nodes(), bias=True)
    f = _populations(9)

    torch.testing.assert_close(module(3.7 * f), 3.7 * module(f))


def test_a_softmax_output_is_positive_and_keeps_the_sum_without_a_correction() -> None:
    f = _populations(9)

    out = _relaxation(_nodes(), softmax=True, correct=False)(f)

    assert (out > 0).all()
    torch.testing.assert_close(out.sum(dim=1), f.sum(dim=1))


def test_a_network_without_biases_has_only_weight_matrices() -> None:
    module = _relaxation(_nodes(), bias=False)

    assert [p.shape for p in module.parameters()] == [
        (50, 9),
        (50, 50),
        (50, 50),
        (9, 50),
    ]
