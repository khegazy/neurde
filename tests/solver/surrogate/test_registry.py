# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Building a hosted surrogate through the registry
(`neurde/solver/surrogate/registry.py`)."""

from __future__ import annotations

from typing import Any, Literal

import pytest
from neurde import build_solver
from neurde.config.components.solver import SurrogateSolverConfig
from neurde.config.components.surrogate import (
    SURROGATE_MODEL_CONFIGS,
    SurrogateModelConfigBase,
)
from neurde.fields import Fields
from neurde.logging import NeurdeProcessLog
from neurde.runtime.distributed.process import single_process_config
from neurde.solver.base import BaseSolver
from neurde.solver.surrogate.models.fno import FNOWrapper
from neurde.solver.surrogate.registry import (
    SURROGATE_MODEL_REGISTRY,
    register_surrogate_model,
)
from neurde.solver.surrogate.rollout import SurrogateRollout
from neurde.solver.surrogate.solver import SurrogateSolver
from tests.support.cases import compose_case
from tests.support.solvers import CPU, surrogate_for


def test_surrogate_compose_builds_hosted_solver() -> None:
    solver = surrogate_for("testing/minimal_compressible", model="fno")

    assert isinstance(solver, BaseSolver)
    assert isinstance(solver, SurrogateSolver)
    assert isinstance(solver, FNOWrapper)
    assert isinstance(solver.rollout_entry, SurrogateRollout)


def test_a_surrogate_builds_on_a_case_with_obstacles() -> None:
    """A learned surrogate steps no obstacles; it ignores the case's rather than
    refusing."""
    solver = surrogate_for("flow_around_objects/cylinder", model="block_cnn")

    assert isinstance(solver, SurrogateSolver)


class ScaledSurrogateConfig(SurrogateModelConfigBase):
    """The block of a network that a project adds: a prediction times a constant."""

    type: Literal["scaled_for_test"] = "scaled_for_test"
    factor: float
    n_dim: int
    channels: int
    observables: list[str]
    output_variables: list[str] | None = None


class ScaledSurrogate(SurrogateSolver):
    def predict(self, fields: Fields) -> Fields:
        return fields


def test_a_model_keeps_the_solver_family_name_for_the_rollout_file() -> None:
    """`neurde_solver` of a rollout is `solver.name`, the family, not the model."""
    assert FNOWrapper.name == "surrogate"


@pytest.fixture
def scaled_surrogate() -> Any:
    """Register the project's network for one test and take it away after."""
    SURROGATE_MODEL_CONFIGS.register(ScaledSurrogateConfig)
    register_surrogate_model("scaled_for_test")(ScaledSurrogate)
    yield
    del SURROGATE_MODEL_CONFIGS.models["scaled_for_test"]
    del SURROGATE_MODEL_REGISTRY["scaled_for_test"]


@pytest.mark.usefixtures("scaled_surrogate")
def test_a_network_that_a_project_registers_is_what_a_case_names() -> None:
    solver = SurrogateSolverConfig.model_validate(
        {
            "model": {
                "type": "scaled_for_test",
                "factor": 3.0,
                "n_dim": 2,
                "channels": 4,
                "observables": ["density"],
            }
        }
    )

    assert isinstance(solver.model, ScaledSurrogateConfig)
    assert solver.model.factor == 3.0
    assert '"factor":3.0' in solver.model_dump_json()


@pytest.mark.usefixtures("scaled_surrogate")
def test_a_network_that_a_project_registers_is_built_for_the_case() -> None:
    run_cfg = compose_case(
        "testing/minimal_compressible",
        [
            "solver=surrogate",
            "++surrogate.type=scaled_for_test",
            "++surrogate.factor=3.0",
        ],
        task="train_surrogate",
    )

    solver = build_solver(
        run_cfg,
        process_config=single_process_config(device=CPU),
        logger=NeurdeProcessLog.null("tests.solver.surrogate"),
        discretization=run_cfg.simulation.discretization,
    )

    assert isinstance(solver, ScaledSurrogate)
    assert solver.model_config["factor"] == 3.0
    assert ScaledSurrogate.name == "surrogate"
