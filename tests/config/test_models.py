# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The model files under ``models/``: complete learned parts that name no case, chosen
with ``model=<name>`` and laid over whichever case's numerics they fit."""

from __future__ import annotations

from pathlib import Path

import pytest
from neurde.config.project import Project
from neurde.runtime.hydra.compose import compose_run_config
from tests.support.cases import CPU_OVERRIDES, compose_case, training_data

COLLISION_CASE = "taylor_green_vortex/Re-50k_Ma-1en1"

TRAINED_ON = {
    "learned_closure_mlp_f": (
        "testing/minimal",
        "train_closure",
        ["task.population=F"],
    ),
    "learned_closure_mlp_g": (
        "testing/minimal_compressible",
        "train_closure",
        ["task.population=G"],
    ),
    "learned_closure_mlp_mhd": (
        "testing/minimal_mhd",
        "train_closure",
        ["task.population=F"],
    ),
    "corbetta": (
        "testing/minimal_compressible",
        "train_solver",
        ["collision@case.collision=bgk/bgk"],
    ),
    "kbc_mlp": (
        "testing/minimal_weakly",
        "train_collision",
        ["collision@case.collision=kbc/numeric/closed_form"],
    ),
    "tau_net": ("testing/minimal_weakly", "train_solver", []),
    "entropic_deq": (COLLISION_CASE, "train_collision", []),
    "entropic_deq_mlp": (COLLISION_CASE, "train_collision", []),
    "entropic_deq_fneq": (
        "doubly_periodic/shear_layer",
        "train_collision",
        [],
    ),
    "entropic_paper_entropy_root_deq": (
        "doubly_periodic/shear_layer",
        "train_collision",
        [],
    ),
    "entropic_mlp": (COLLISION_CASE, "train_collision", []),
    "entropic_mlp_reynolds": (COLLISION_CASE, "train_collision", []),
    "entropic_mlp_tau": (COLLISION_CASE, "train_collision", []),
    "entropic_mlp_fneq": (
        "doubly_periodic/shear_layer",
        "train_collision",
        [],
    ),
}
"""Each model with a case of the physics it fits and the task that trains it."""


def test_every_model_file_has_a_case_it_is_trained_on() -> None:
    assert {p.stem for p in Path(Project.current().models).glob("*.yaml")} == set(
        TRAINED_ON
    )


@pytest.mark.parametrize("model", sorted(TRAINED_ON))
def test_a_model_is_trained_on_a_case_that_fits_it(model: str) -> None:
    case, task, extra = TRAINED_ON[model]

    run_cfg = compose_case(case, [f"model={model}", *extra], task=task)

    assert run_cfg.model is not None
    assert run_cfg.model.equilibrium_closure or run_cfg.model.collision


@pytest.mark.parametrize("model", sorted(TRAINED_ON))
def test_a_model_is_laid_over_the_numerics_of_the_case_it_is_deployed_on(
    model: str,
) -> None:
    case, _, extra = TRAINED_ON[model]
    states_case = [
        item for item in extra if item.startswith(("++case.", "collision@case."))
    ]
    simulate = compose_case(case, states_case)

    run_cfg = compose_case(case, [f"model={model}", *states_case], task="eval_solver")

    assert (
        run_cfg.model is not None
        and run_cfg.equilibrium_closures is not None
        and simulate.equilibrium_closures
    )
    learned = run_cfg.model.equilibrium_closure or {}
    assert set(run_cfg.equilibrium_closures) == set(simulate.equilibrium_closures)
    assert all(
        run_cfg.equilibrium_closures[dist] != simulate.equilibrium_closures[dist]
        for dist in learned
    )
    kept = run_cfg.equilibrium_closures.keys() - learned.keys()
    assert all(
        run_cfg.equilibrium_closures[dist] == simulate.equilibrium_closures[dist]
        for dist in kept
    )
    assert run_cfg.collision == (run_cfg.model.collision or simulate.collision)


def test_a_training_task_without_a_model_is_refused() -> None:
    with pytest.raises(ValueError, match="choose a model with model="):
        compose_run_config(
            [*training_data("testing/minimal"), "task=train_collision", *CPU_OVERRIDES]
        )


def test_a_model_may_not_learn_a_population_its_physics_does_not_advect() -> None:
    with pytest.raises(ValueError, match=r"does not advect"):
        compose_case(
            "testing/minimal", ["model=learned_closure_mlp_g"], task="eval_solver"
        )
