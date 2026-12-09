# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""A collision that a project registers is what a case names and runs."""

from __future__ import annotations

from collections.abc import Iterator
from typing import ClassVar, Literal

import pytest
import torch
from neurde.config.common.collision import COLLISION_CONFIGS, CollisionConfigBase
from neurde.fields import Fields
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.lbm.collisions import get_collision
from neurde.solver.lbm.collisions.common.base_collision import BaseCollision
from neurde.solver.lbm.collisions.common.collision_registry import (
    COLLISION_REGISTRY,
    register_collision,
)
from neurde.units.relaxation import relaxation_rate
from pydantic import ValidationError
from tests.support.assertions import narrow
from tests.support.cases import compose_case
from tests.support.contexts import CPU64
from tests.support.fields import lattice_carrier
from tests.support.solvers import build_solver

CASE = "testing/minimal_weakly"
TAG = "scaled_bgk_for_test"
FACTOR = 0.5


class ScaledBGKConfig(CollisionConfigBase):
    """The block of a collision that a project adds: BGK at a fraction of the rate."""

    STABILIZERS_TAKEN: ClassVar[frozenset[str]] = frozenset()

    type: Literal["scaled_bgk_for_test"] = "scaled_bgk_for_test"
    factor: float


class ScaledBGK(BaseCollision[ScaledBGKConfig]):
    """Relax a population at ``factor`` times the BGK rate."""

    def forward(
        self,
        fields: Fields,
        *,
        dist_label: str,
        state_equilibrium: torch.Tensor | None = None,
        stabilized: bool = True,
    ) -> None:
        del state_equilibrium, stabilized
        F, Feq = fields.dists[dist_label], fields.dists[dist_label + "eq"]
        rate = self.config.factor * relaxation_rate(fields.mesoscopic["time_scale"])
        fields.dists[f"{dist_label}_collided"] = F + rate * (Feq - F)


@pytest.fixture
def scaled_bgk() -> Iterator[None]:
    """Register the project's collision for one test and take it away after."""
    COLLISION_CONFIGS.register(ScaledBGKConfig)
    register_collision(TAG)(ScaledBGK)
    yield
    del COLLISION_CONFIGS.models[TAG]
    del COLLISION_REGISTRY[TAG]


def named(*extra: str) -> list[str]:
    """The overrides that make the collision of the case the project's."""
    return [
        "++case.collision.stabilizer=null",
        f"++case.collision.type={TAG}",
        f"++case.collision.factor={FACTOR}",
        *extra,
    ]


@pytest.mark.usefixtures("scaled_bgk")
def test_a_collision_that_a_project_registers_is_what_a_case_names() -> None:
    run_cfg = compose_case(CASE, named())

    collision = narrow(run_cfg.case.collision, ScaledBGKConfig)
    assert collision.factor == FACTOR
    assert '"factor":0.5' in collision.model_dump_json()


@pytest.mark.usefixtures("scaled_bgk")
def test_a_collision_that_a_project_registers_relaxes_at_its_rate() -> None:
    config = ScaledBGKConfig(factor=FACTOR)
    F = torch.rand(1, 9, 3, 3, dtype=torch.float64)
    Feq = torch.rand(1, 9, 3, 3, dtype=torch.float64)
    tau = torch.full((1, 1, 3, 3), 0.8, dtype=torch.float64)
    fields = lattice_carrier({}, {"F": F, "Feq": Feq}, {"time_scale": tau})

    collision = get_collision(config, CPU64)
    collision(fields, dist_label="F")

    torch.testing.assert_close(
        fields.dists["F_collided"], F + FACTOR * relaxation_rate(tau) * (Feq - F)
    )


@pytest.mark.usefixtures("scaled_bgk")
def test_the_solver_builds_the_collision_that_a_project_registers() -> None:
    solver, _ = build_solver(compose_case(CASE, named()))

    assert isinstance(kinetic_solver_of(solver).collision, ScaledBGK)


@pytest.mark.usefixtures("scaled_bgk")
def test_a_collision_that_takes_no_stabilizer_refuses_one() -> None:
    with pytest.raises(ValidationError, match="discards a stabilizer"):
        compose_case(
            CASE,
            named("++case.collision.stabilizer={type: kbc}"),
        )
