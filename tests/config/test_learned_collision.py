# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
``model.collision``: the learned collisions of a run, and the runs that refuse them.

The block is ``{type: learned, method: corbetta, populations: [...]}``. A learned
collision replaces the relaxation of each population it names by a network that reads
neither the relaxation time nor a stabilizer's scale, so what acts on the numeric
collision through those is refused where the run is composed, not ignored.
"""

from __future__ import annotations

import pytest
from neurde.config.collisions.learned.corbetta import CorbettaCollision
from pydantic import ValidationError
from tests.support.assertions import narrow
from tests.support.cases import compose_case

COMPRESSIBLE = "testing/minimal_compressible"
"""A case of two populations, F and G, whose collision is entropic with ``piecewise``."""
BGK = "collision@case.collision=bgk/bgk"
FORCED_HIT = "homogeneous_isotropic_turbulence/Re-1k_Ma-1en1_linear_forced_3d"


def test_a_deploy_run_learns_the_collisions_the_model_names() -> None:
    run_cfg = compose_case(COMPRESSIBLE, (BGK, "model=corbetta"), task="train_solver")

    assert run_cfg.model is not None
    assert run_cfg.model.collision is not None
    assert run_cfg.model.collision.type == "learned"
    assert run_cfg.model.collision.method == "corbetta"
    collision = narrow(run_cfg.collision, CorbettaCollision)
    assert collision.populations == ["F", "G"]
    assert collision.hidden == [50, 50, 50]


def test_a_simulate_run_keeps_the_numeric_collision_of_its_case() -> None:
    run_cfg = compose_case(COMPRESSIBLE, (BGK, "model=corbetta"))

    assert run_cfg.collision is run_cfg.case.collision


def test_a_model_that_only_learns_a_collision_has_something_to_train() -> None:
    run_cfg = compose_case(
        COMPRESSIBLE,
        (BGK, "model=corbetta", "model.collision.populations=[F]"),
        task="train_solver",
    )

    assert narrow(run_cfg.collision, CorbettaCollision).populations == ["F"]


def test_a_learned_collision_names_at_least_one_population() -> None:
    with pytest.raises(ValidationError, match="populations"):
        compose_case(
            COMPRESSIBLE,
            (BGK, "model=corbetta", "model.collision.populations=[]"),
            task="train_solver",
        )


def test_a_learned_collision_of_every_population_composes_on_a_case_with_a_method() -> (
    None
):
    """The case's collision relaxes no population, so its method is not used."""
    run_cfg = compose_case(COMPRESSIBLE, ("model=corbetta",), task="train_solver")

    assert narrow(run_cfg.collision, CorbettaCollision).populations == ["F", "G"]


def test_a_learned_mass_population_beside_a_case_collision_with_a_method_is_refused() -> (
    None
):
    """
    G would relax with the case's ``piecewise`` scale, which nothing measures once F is
    learned.

    The message names the populations left out and the method (decision 43).
    """
    with pytest.raises(ValueError, match=r"leaves \['G'\].*'piecewise'"):
        compose_case(
            COMPRESSIBLE,
            ("model=corbetta", "model.collision.populations=[F]"),
            task="train_solver",
        )


@pytest.mark.parametrize(
    ("case", "overrides", "message"),
    [
        pytest.param(
            FORCED_HIT,
            [BGK, "model=corbetta", "model.collision.populations=[F]"],
            "does not take a forcing term",
            id="a forcing term",
        ),
        pytest.param(
            "taylor_green_vortex/Re-50k_Ma-1en1",
            [
                BGK,
                "model=corbetta",
                "model.collision.populations=[F]",
                "+subgrid/eddy@case.subgrid.eddy=smagorinsky",
            ],
            "case.subgrid.eddy adds to the relaxation time",
            id="a subgrid closure",
        ),
        pytest.param(
            "taylor_green_vortex/Re-50k_Ma-1en1",
            [BGK, "model=corbetta"],
            r"collisions for \['G'\]",
            id="a population the physics does not advect",
        ),
    ],
)
def test_a_run_a_learned_collision_cannot_act_in_is_refused(
    case: str, overrides: list[str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        compose_case(case, overrides, task="train_solver")


def test_a_finite_volume_case_has_no_collision_to_replace() -> None:
    with pytest.raises(ValidationError, match=r"finite-volume case has none"):
        compose_case("sod/default", ["model=corbetta"], task="eval_solver")


def test_a_learned_collision_of_the_energy_population_may_keep_the_case_method() -> (
    None
):
    """The method sets the scale F relaxes with, and F is still the case's."""
    run_cfg = compose_case(
        COMPRESSIBLE,
        ("model=corbetta", "model.collision.populations=[G]"),
        task="train_solver",
    )

    assert narrow(run_cfg.collision, CorbettaCollision).populations == ["G"]
    assert run_cfg.case.collision is not None
    assert run_cfg.case.collision.method == "piecewise"
