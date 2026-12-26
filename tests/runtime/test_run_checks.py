# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/runtime/run_checks.py`: the checks of a run that need the physics and calculator
registries.

The config models cannot hold them, because the registries lie above the config layer.
Each rule is tested three ways: the model alone accepts the run, the check refuses it
with the rule's message, and compose refuses it end to end.
"""

from __future__ import annotations

import pytest
from neurde.config.run_models import NeurdeRunConfig
from neurde.runtime.hydra.compose import run_fields
from neurde.runtime.run_checks import (
    check_case_has_an_initializer,
    check_run_against_registries,
)
from tests.support.cases import compose_case, compose_case_cfg
from tests.support.solvers import learned_entropic_overrides

BGK = "collision=bgk/bgk"

UNADVECTED_CLOSURE = pytest.param(
    "testing/minimal",
    "simulate",
    ["model=learned_closure_mlp_g"],
    r"learns closures for \['G'\], which the 'acoustic' physics does not advect",
    id="a closure for a population the physics does not advect",
)
NO_CLOSURE = pytest.param(
    "testing/minimal",
    "simulate",
    ["++equilibrium_closure=null"],
    r"states no equilibrium closure for the populations \['F'\] of 'acoustic'",
    id="a lattice run with no closure for a population",
)
METHOD_BESIDE_MASS = pytest.param(
    "testing/minimal_compressible",
    "train_solver",
    ["model=corbetta", "model.collision.populations=[F]"],
    r"relaxes F and leaves \['G'\] to the case's entropic collision, whose 'piecewise'",
    id="a case collision with a method beside a learned mass population",
)
UNSIGNED_COLLISION = pytest.param(
    "taylor_green_vortex/Re-50k_Ma-1en1",
    "train_solver",
    [BGK, "model=corbetta"],
    r"collisions for \['G'\], which the .* physics does not advect as an unsigned",
    id="a collision for a population that is not an unsigned scalar",
)
DATA_NORMALIZATION_WITH_A_FIT = pytest.param(
    "testing/minimal",
    "simulate",
    ["data_normalization.type=robust_asinh"],
    "no pre-pass fits a data normalization",
    id="a data normalization that needs a fit",
)
FEATURE_NORMALIZATION_WITHOUT_AN_OUTPUT = pytest.param(
    "testing/minimal_entropic",
    "train_collision",
    [
        *learned_entropic_overrides(
            "mlp",
            layer_widths=[-1, 8, 1],
            feature_normalization={"type": "batch"},
        )
    ],
    "denormalize an output",
    id="a feature normalization that cannot denormalize the scale",
)
COLLISION_DATASET_TRAIN = pytest.param(
    "doubly_periodic/shear_layer",
    "train_collision",
    ["model=entropic_deq_fneq", "task.train.dataset.input_dists=[F]"],
    r"collision reads \['Feq'\] from each batch",
    id="a collision dataset without what the model reads, train",
)
COLLISION_DATASET_EVAL = pytest.param(
    "doubly_periodic/shear_layer",
    "eval_collision",
    ["model=entropic_deq_fneq", "task.eval.dataset.input_dists=[F]"],
    r"collision reads \['Feq'\] from each batch",
    id="a collision dataset without what the model reads, eval",
)
COLLISION_DATASET_FILTER = pytest.param(
    "doubly_periodic/shear_layer",
    "train_collision",
    [
        *learned_entropic_overrides(
            "mlp",
            layer_widths=[-1, 8, 1],
            filter={
                "type": "threshold",
                "variable": "F",
                "calculator": {"type": "neq", "variations": ["L2"]},
                "cutoff": 1e-3,
            },
        ),
        "task.train.dataset.input_dists=[F]",
    ],
    r"collision reads \['Feq'\] from each batch",
    id="a collision dataset without what the model's filter reads",
)
REFUSED = [
    UNADVECTED_CLOSURE,
    NO_CLOSURE,
    METHOD_BESIDE_MASS,
    UNSIGNED_COLLISION,
    DATA_NORMALIZATION_WITH_A_FIT,
    FEATURE_NORMALIZATION_WITHOUT_AN_OUTPUT,
    COLLISION_DATASET_TRAIN,
    COLLISION_DATASET_EVAL,
    COLLISION_DATASET_FILTER,
]


def _validated_without_the_checks(
    case: str, task: str, overrides: list[str]
) -> NeurdeRunConfig:
    """The run of a composed case that the model accepts, before the registry checks."""
    return NeurdeRunConfig.model_validate(
        run_fields(compose_case_cfg(case, overrides, task=task))
    )


@pytest.mark.parametrize(("case", "task", "overrides", "message"), REFUSED)
def test_the_checks_refuse_what_the_model_alone_accepts(
    case: str, task: str, overrides: list[str], message: str
) -> None:
    run_cfg = _validated_without_the_checks(case, task, overrides)

    with pytest.raises(ValueError, match=message):
        check_run_against_registries(run_cfg)


@pytest.mark.parametrize(("case", "task", "overrides", "message"), REFUSED)
def test_compose_refuses_a_run_the_checks_refuse(
    case: str, task: str, overrides: list[str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        compose_case(case, overrides, task=task)


@pytest.mark.parametrize(
    ("case", "task", "overrides"),
    [
        (
            "testing/minimal_compressible",
            "train_solver",
            [BGK, "model=corbetta"],
        ),
        (
            "doubly_periodic/shear_layer",
            "train_collision",
            ["model=entropic_deq_fneq"],
        ),
        ("testing/minimal", "simulate", []),
    ],
)
def test_the_checks_pass_a_run_the_registries_serve(
    case: str, task: str, overrides: list[str]
) -> None:
    run_cfg = _validated_without_the_checks(case, task, overrides)

    assert check_run_against_registries(run_cfg) is None


def test_a_simulate_case_needs_an_initializer_that_its_group_registers() -> None:
    """The pre-flight check asks the loader, so a case id that ``initialize.py`` does
    not list fails with the loader's message before the run builds a solver."""
    listed = _validated_without_the_checks("testing/minimal", "simulate", [])
    unlisted = _validated_without_the_checks(
        "testing/minimal", "simulate", ["++id=unlisted"]
    )

    assert check_case_has_an_initializer(listed) is None
    with pytest.raises(
        ValueError, match="registers no initializer for case 'unlisted'"
    ):
        check_case_has_an_initializer(unlisted)


def test_a_task_that_paints_no_initial_state_needs_no_initializer() -> None:
    unlisted = _validated_without_the_checks(
        "testing/minimal", "train_solver", ["++id=unlisted"]
    )

    assert check_case_has_an_initializer(unlisted) is None
