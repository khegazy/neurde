# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Halfway bounce-back (`...boundaries.walls.post_stream`): the population a solid
neighbour received returns to the fluid cell it left."""

from __future__ import annotations

import torch
from neurde.lattice.lattice import opposite_direction_indices
from neurde.solver.lbm.boundaries.walls.links import (
    extract_fluid_solid_links,
)
from neurde.solver.lbm.boundaries.walls.post_stream import (
    halfway_bounce_back_post_stream,
)
from tests.support.physics import lattice


def test_halfway_bounce_back_reflects_the_known_population() -> None:
    """Fluid at x = 1 streams into the solid at x = 0 along (-1, 0); the reflected
    population arrives on the opposite channel of the fluid cell."""
    d2q9 = lattice("D2Q9")
    solid = torch.zeros(6, 6, dtype=torch.bool)
    solid[0, :] = True
    links = extract_fluid_solid_links(solid, d2q9.integer_links)
    into_solid = next(
        q
        for q in range(d2q9.Q)
        if int(d2q9.integer_links[q, 0]) == -1 and int(d2q9.integer_links[q, 1]) == 0
    )
    reflected = int(opposite_direction_indices(d2q9.integer_links)[into_solid])
    f = torch.zeros(1, 9, 6, 6, dtype=torch.float64)
    f[0, into_solid, 0, 3] = 7.0  # the solid neighbour holds the outgoing population

    out = halfway_bounce_back_post_stream(f, links)

    assert float(out[0, reflected, 1, 3]) == 7.0


def test_halfway_bounce_back_is_mass_neutral_once_links_are_bounced() -> None:
    """Once incoming links already hold the reflected value, a second bounce-back leaves
    the fluid mass unchanged."""
    solid = torch.zeros(8, 8, dtype=torch.bool)
    solid[0, :] = True
    links = extract_fluid_solid_links(solid, lattice("D2Q9").integer_links)
    f = torch.rand(1, 9, 8, 8, dtype=torch.float64)
    fluid = ~solid

    bounced = halfway_bounce_back_post_stream(f, links)
    again = halfway_bounce_back_post_stream(bounced, links)

    torch.testing.assert_close(
        again[:, :, fluid].sum(), bounced[:, :, fluid].sum(), rtol=0, atol=1e-12
    )
