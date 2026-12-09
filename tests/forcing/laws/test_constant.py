# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The constant forcing law (neurde/forcing/laws/constant.py)."""

from __future__ import annotations

import pytest
import torch
from neurde.forcing import ForcingLaw
from neurde.forcing.laws.constant import ConstantForcing
from tests.support.forcing import forcing_law, momentum_fields


@pytest.mark.parametrize(
    ("grid", "force"),
    [((4, 5), [1.0e-5, -2.0e-5]), ((4, 4, 4), [1.0e-5, 0.0, 3.0e-6])],
    ids=["2d", "3d"],
)
def test_constant_law_is_the_uniform_force_density(
    grid: tuple[int, ...], force: list[float]
) -> None:
    """The source is ``rho * g`` in every cell, whatever the velocity."""
    law = forcing_law(
        f"{{type: constant, force: {force}}}", grid=grid, kind=ConstantForcing
    )
    assert isinstance(law, ForcingLaw)
    fields = momentum_fields(grid)

    sources, state = law.calculate_sources(fields, dt=1.0, step=0, state=None)

    expected = fields["density"] * torch.tensor(force, dtype=torch.float64).reshape(
        1, len(grid), *([1] * len(grid))
    )
    torch.testing.assert_close(sources["momentum"], expected)
    assert state is None


def test_constant_law_accepts_every_time_step() -> None:
    law = forcing_law("{type: constant, force: [1.0e-5, 0.0]}", kind=ConstantForcing)
    law.validate_time_step(1.0e6)
    assert law is not None


def test_a_constant_law_states_its_force_and_no_response() -> None:
    """What the LBM half step reads: the force, which does not follow the velocity."""
    law = forcing_law(
        "{type: constant, force: [1.0e-5, -2.0e-5]}", kind=ConstantForcing
    )
    fields = momentum_fields((4, 5))

    source = law.half_step_source(fields, step=3)

    assert source is not None
    assert source.response is None and source.mass is None
    sources, _ = law.calculate_sources(fields, dt=1.0, step=3, state=None)
    torch.testing.assert_close(source.force, sources["momentum"])
