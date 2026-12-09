# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Building the configured forcing law (neurde/forcing/registry.py and the LBM build in
neurde/solver/lbm/forcing/build.py), through real solvers."""

from __future__ import annotations

import pytest
import torch
from neurde.forcing.laws.linear import LinearForcingTerm
from neurde.forcing.laws.random_modes import RandomModesForcingTerm
from neurde.simulation.access import kinetic_solver_of
from pydantic import ValidationError
from tests.support.cases import compose_case
from tests.support.forcing import LINEAR, RANDOM_MODES, forcing_law
from tests.support.solvers import fresh_solver_for, solver_for


def test_no_forcing_law_is_built_without_forcing_config() -> None:
    assert kinetic_solver_of(solver_for("testing/minimal_weakly")).forcing_term is None


def test_linear_law_is_built_from_the_validated_config() -> None:
    law = forcing_law("{type: linear, rate: 0.25}", grid=(8, 8, 8))

    assert isinstance(law, LinearForcingTerm)
    torch.testing.assert_close(law.rate, torch.tensor(0.25, dtype=torch.float64))
    assert law.context.grid.D == 3


@pytest.mark.parametrize(
    ("config", "law_type"),
    [(LINEAR, LinearForcingTerm), (RANDOM_MODES, RandomModesForcingTerm)],
    ids=["linear", "random_modes"],
)
def test_the_registered_law_type_is_the_one_configured(
    config: str, law_type: type
) -> None:
    assert isinstance(forcing_law(config, grid=(8, 8)), law_type)


def test_a_law_states_no_population_rule() -> None:
    """Guo is the one rule that puts a force into the populations, so there is nothing
    to choose and no ``application`` to state."""
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        compose_case(
            "testing/minimal_weakly",
            ["+case.physics.forcing_term={type: linear, rate: 0.01, application: guo}"],
        )


def test_a_force_builds_in_single_precision() -> None:
    law = "+case.physics.forcing_term={type: linear, rate: 0.01}"

    built = kinetic_solver_of(
        fresh_solver_for("testing/minimal_weakly", law, "precision.dtype=float32")
    ).forcing_term

    assert isinstance(built, LinearForcingTerm)
