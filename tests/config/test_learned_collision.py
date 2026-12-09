# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
``model.collision``: the learned collisions of a run, and the runs that refuse them.

A learned collision replaces the relaxation of its population by a network that reads
neither the relaxation time nor a stabilizer's scale, so what acts on the numeric
collision through those is refused where the run is composed, not ignored.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from tests.support.cases import compose_case

COMPRESSIBLE = "testing/minimal_compressible"
NO_STABILIZER = "++case.collision.stabilizer=null"
FORCED_HIT = "homogeneous_isotropic_turbulence/Re-1k_Ma-1en1_linear_forced_3d"


def test_a_deploy_run_learns_the_collisions_the_model_names() -> None:
    run_cfg = compose_case(
        COMPRESSIBLE, (NO_STABILIZER, "model=corbetta"), task="train_solver"
    )

    assert run_cfg.learned_collisions is not None
    assert set(run_cfg.learned_collisions) == {"F", "G"}
    assert run_cfg.learned_collisions["F"].hidden == [50, 50, 50]


def test_a_simulate_run_keeps_the_numeric_collision_of_its_case() -> None:
    run_cfg = compose_case(COMPRESSIBLE, (NO_STABILIZER, "model=corbetta"))

    assert run_cfg.learned_collisions is None


def test_a_model_that_only_learns_a_collision_has_something_to_train() -> None:
    run_cfg = compose_case(
        COMPRESSIBLE,
        (NO_STABILIZER, "model=corbetta", "~model.collision.G"),
        task="train_solver",
    )

    assert set(run_cfg.learned_collisions or {}) == {"F"}


@pytest.mark.parametrize(
    ("case", "overrides", "message"),
    [
        pytest.param(
            COMPRESSIBLE,
            ["model=corbetta"],
            "a stabilizer would never run",
            id="a stabilizer of the case on a learned mass population",
        ),
        pytest.param(
            COMPRESSIBLE,
            [
                NO_STABILIZER,
                "model=corbetta",
                "+model.stabilizer={type: mlp, input_dists: [F], input_observables: "
                "[density, velocity], layer_widths: [-1, 8, 1]}",
            ],
            "a stabilizer would never run",
            id="a learned stabilizer on a learned mass population",
        ),
        pytest.param(
            FORCED_HIT,
            ["model=corbetta", "~model.collision.G"],
            "does not take a forcing term",
            id="a forcing term",
        ),
        pytest.param(
            "taylor_green_vortex/Re-50k_Ma-1en1",
            [
                NO_STABILIZER,
                "model=corbetta",
                "~model.collision.G",
                "+subgrid/eddy@case.subgrid.eddy=smagorinsky",
            ],
            "case.subgrid.eddy adds to the relaxation time",
            id="a subgrid closure",
        ),
        pytest.param(
            "taylor_green_vortex/Re-50k_Ma-1en1",
            [NO_STABILIZER, "model=corbetta"],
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


def test_a_learned_collision_of_the_energy_population_may_keep_the_case_stabilizer() -> (
    None
):
    """The stabilizer sets the scale F relaxes with, and F is still the case's."""
    run_cfg = compose_case(
        COMPRESSIBLE, ("model=corbetta", "~model.collision.F"), task="train_solver"
    )

    assert set(run_cfg.learned_collisions or {}) == {"G"}
    assert run_cfg.stabilizer is not None
