# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/solver/finite_volume/amr/space.py`: the coordinates populations are transferred in.

They are the populations: nothing is moved into other coordinates.
"""

from __future__ import annotations

import torch
from neurde.solver.finite_volume.amr.space import PopulationSpace
from tests.support.finite_volume_amr import BOX, levels


def test_the_coordinates_are_the_populations() -> None:
    """The cells asked for take what they are given and the others keep what they had."""
    built = levels()
    space = PopulationSpace(built.coarse)
    fields = built.coarse_fields
    (label,) = space.labels
    expected = fields.dists[label].clone()
    coordinates = space.encode(fields)
    assert coordinates[label] is fields.dists[label]
    given = {label: 2.0 * expected}
    cells = torch.zeros((1, 1, BOX, BOX), dtype=torch.bool)
    cells[..., :4, :] = True

    space.decode(fields, given, cells)

    torch.testing.assert_close(
        fields.dists[label][..., :4, :], 2.0 * expected[..., :4, :]
    )
    assert torch.equal(fields.dists[label][..., 4:, :], expected[..., 4:, :])
