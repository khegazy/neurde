# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Li's mesoscopic Robin reconstruction (`...boundaries.mesoscopic_reconstruction`): how
the unknown populations at a face are rebuilt from the known ones."""

from __future__ import annotations

import pytest
import torch
from neurde.lattice.lattice import opposite_direction_indices
from neurde.solver.lbm.boundaries.boundary_ops import channel_weights
from neurde.solver.lbm.boundaries.mesoscopic_reconstruction import (
    add_link_flux_increment,
    flux_shares,
    link_flux_shares,
    robin_m_scheme_unknowns,
)
from neurde.solver.lbm.boundaries.walls.links import (
    extract_fluid_solid_links,
)
from neurde.solver.lbm.boundaries.walls.post_stream import (
    halfway_bounce_back_post_stream,
)
from tests.support.physics import lattice

D2Q9 = lattice("D2Q9")
OPPOSITE = opposite_direction_indices(D2Q9.integer_links)
_C_X = D2Q9.integer_links[:, 0]
# A high-x face has outgoing channels c_x > 0, so its unknowns are the c_x < 0 ones.
UNKNOWN = (_C_X < 0).nonzero(as_tuple=False).flatten()
KNOWN = (_C_X >= 0).nonzero(as_tuple=False).flatten()


WEIGHTS = channel_weights(D2Q9, None)[0]


def _robin(
    face_distance: float, *, flux: float = 0.0, arrived: torch.Tensor | None = None
) -> tuple[torch.Tensor, ...]:
    """
    The Robin unknowns for random populations at *face_distance*, with the arrays used.

    *arrived* replaces the post-stream populations ``F`` of the face node.
    """
    generator = torch.Generator().manual_seed(5)
    F, Fc, Fc_in = (
        torch.randn(1, 9, 4, generator=generator, dtype=torch.float64) for _ in range(3)
    )
    F = F if arrived is None else arrived
    out = robin_m_scheme_unknowns(
        F,
        collided_face=Fc,
        collided_interior=Fc_in,
        face_distance=face_distance,
        unknown=UNKNOWN,
        opposite=OPPOSITE,
        flux_share=flux_shares(WEIGHTS, UNKNOWN),
        delta_flux=flux,
    )
    return out, F, Fc, Fc_in


def test_flux_shares_add_up_to_the_increment_in_proportion_to_the_weights() -> None:
    shares = flux_shares(WEIGHTS, UNKNOWN)

    assert float(shares.sum()) == pytest.approx(1.0, abs=1e-14)
    torch.testing.assert_close(shares, 6.0 * WEIGHTS[UNKNOWN])


def test_robin_at_the_half_grid_distance_bounces_back_the_outgoing_population() -> None:
    """Zero flux: ``h_a = h_rel,a'(A)``, from the post-collision array (the post-stream one
    holds what arrived from the next node in)."""
    out, _, Fc, _ = _robin(0.5)

    for a in UNKNOWN.tolist():
        torch.testing.assert_close(out[:, a], Fc[:, int(OPPOSITE[a])])


def test_robin_at_the_half_grid_distance_adds_the_flux_split_over_the_unknowns() -> (
    None
):
    flux = 0.3
    out, _, Fc, _ = _robin(0.5, flux=flux)
    shares = flux_shares(WEIGHTS, UNKNOWN)

    for share, a in zip(shares.tolist(), UNKNOWN.tolist(), strict=True):
        torch.testing.assert_close(out[:, a], Fc[:, int(OPPOSITE[a])] + flux * share)
    delivered = torch.stack(
        [out[:, a] - Fc[:, int(OPPOSITE[a])] for a in UNKNOWN.tolist()]
    ).sum(dim=0)
    torch.testing.assert_close(delivered, torch.full_like(delivered, flux))


def test_robin_leaves_the_known_populations_and_ignores_the_post_stream_outgoing_ones() -> (
    None
):
    out, F, *_ = _robin(0.75, flux=0.1)
    outgoing = [int(OPPOSITE[a]) for a in UNKNOWN.tolist()]
    other = F.clone()
    other[:, outgoing] += 5.0  # what arrived from the next node in: not the partner

    again, *_ = _robin(0.75, flux=0.1, arrived=other)

    assert torch.equal(out[:, KNOWN], F[:, KNOWN])
    assert torch.equal(again[:, KNOWN], other[:, KNOWN])
    torch.testing.assert_close(again[:, UNKNOWN], out[:, UNKNOWN])


def test_robin_m_scheme_full_distance_matches_li_eq_29() -> None:
    """
    Li Eq.

    (29), d = 1: ``[0.5 h_rel,3(A) - 0.5 h_rel,1(E) + 1.5 h_rel,1(A) + Δh] / 1.5``.
    """
    west_mask = (D2Q9.integer_links == torch.tensor([-1, 0], dtype=torch.int32)).all(
        dim=-1
    )
    west = int(torch.nonzero(west_mask).item())
    partner = int(OPPOSITE[west])
    Fc = torch.zeros(1, 9, 1, dtype=torch.float64)
    Fc_in = torch.zeros(1, 9, 1, dtype=torch.float64)
    Fc[0, partner, 0] = 2.0  # h_rel,1(A)
    Fc_in[0, partner, 0] = 4.0  # h_rel,1(E)
    Fc[0, west, 0] = 6.0  # h_rel,3(A)

    out = robin_m_scheme_unknowns(
        torch.zeros(1, 9, 1, dtype=torch.float64),
        collided_face=Fc,
        collided_interior=Fc_in,
        face_distance=1.0,
        unknown=torch.tensor([west], dtype=torch.long),
        opposite=OPPOSITE,
        flux_share=torch.ones(1, dtype=torch.float64),
        delta_flux=0.5,
    )

    # 1 / 1.5 * (0.5 * 6 - 0.5 * 4 + 1.5 * 2 + 0.5) = 4.5 / 1.5 = 3
    assert abs(float(out[0, west, 0]) - 3.0) < 1e-12


def test_robin_m_scheme_is_continuous_at_the_half_grid_distance() -> None:
    below, *_ = _robin(0.5 - 1e-9, flux=0.2)
    above, *_ = _robin(0.5 + 1e-9, flux=0.2)
    at, *_ = _robin(0.5, flux=0.2)

    torch.testing.assert_close(below, at, rtol=0, atol=1e-8)
    torch.testing.assert_close(above, at, rtol=0, atol=1e-8)


def test_add_link_flux_increment_after_halfway_bounce_back() -> None:
    solid = torch.zeros(6, 6, dtype=torch.bool)
    solid[0, :] = True
    links = extract_fluid_solid_links(solid, D2Q9.integer_links)
    g = torch.randn(1, 9, 6, 6, dtype=torch.float64)
    bounced = halfway_bounce_back_post_stream(g, links)

    assert torch.equal(add_link_flux_increment(bounced, links, 0.0), bounced)


def test_link_flux_shares_give_each_wall_node_one_face_element() -> None:
    solid = torch.zeros(6, 6, dtype=torch.bool)
    solid[0, :] = True
    links = extract_fluid_solid_links(solid, D2Q9.integer_links)

    shares = link_flux_shares(links, WEIGHTS)

    per_node = torch.zeros(36, dtype=torch.float64).index_add_(
        0, links.fluid_flat, shares
    )
    assert torch.equal(per_node > 0, links.fluid_mask.reshape(-1))
    torch.testing.assert_close(
        per_node[links.fluid_mask.reshape(-1)],
        torch.ones(int(links.fluid_mask.sum()), dtype=torch.float64),
    )
