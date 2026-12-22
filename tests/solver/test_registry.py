# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The solver registry (`neurde/solver/registry.py`): importing a solver module registers
its class under the ``solver.type`` a case names."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal, override

import pytest
from neurde import build_solver
from neurde.config.collisions.common.base_collision import CollisionConfigBase
from neurde.config.collisions.entropic.learned.mlp import EntropicMLPCollision
from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.closure import LevermoreClosure
from neurde.config.components.solver import (
    SOLVER_CONFIGS,
    LBMSolverConfig,
    SolverConfigBase,
)
from neurde.config.physics.base import PhysicsBlockConfig
from neurde.config.run_models import SolverRunConfig
from neurde.equilibrium_closures import get_equilibrium
from neurde.fields import Fields
from neurde.logging import NeurdeProcessLog
from neurde.physics_schemes import get_physics
from neurde.physics_schemes.registry import get_physics_class
from neurde.runtime.distributed.process import single_process_config
from neurde.solver import get_solver_class
from neurde.solver.finite_volume.solver import FiniteVolumeSolver
from neurde.solver.lbm.collisions import get_collision, get_stabilizer
from neurde.solver.lbm.solver import LBMSolver
from neurde.solver.registry import SOLVER_REGISTRY, register_solver
from neurde.solver.surrogate.solver import SurrogateSolver
from tests.support.assertions import narrow
from tests.support.cases import compose_case
from tests.support.contexts import CPU64, case_context
from tests.support.physics import lattice
from tests.support.solvers import CPU


def test_the_finite_volume_solver_type_maps_to_the_finite_volume_solver() -> None:
    assert SOLVER_REGISTRY["finite_volume"] is FiniteVolumeSolver


def test_the_lbm_solver_type_maps_to_the_lbm_solver() -> None:
    assert SOLVER_REGISTRY["lbm"] is LBMSolver


@pytest.mark.parametrize(
    "runner",
    [
        pytest.param(
            lambda: get_stabilizer(
                EntropicMLPCollision.model_construct(type="missing"),
                LatticeConfig(type="D2Q9"),
                logger=NeurdeProcessLog.null("tests.registry"),
                context=case_context(compose_case("testing/minimal")),
            ),
            id="stabilizer",
        ),
        pytest.param(
            lambda: get_equilibrium(
                LevermoreClosure.model_construct(type="missing"),
                "F",
                LatticeConfig(type="D2Q9"),
                logger=NeurdeProcessLog.null("tests.registry"),
                context=case_context(compose_case("testing/minimal")),
            ),
            id="equilibrium",
        ),
        pytest.param(
            lambda: get_solver_class(LBMSolverConfig.model_construct(type="missing")),
            id="solver",
        ),
        pytest.param(
            lambda: get_collision(
                CollisionConfigBase.model_construct(type="missing"), CPU64
            ),
            id="collision",
        ),
    ],
)
def test_an_unregistered_type_names_itself_and_lists_what_is_registered(
    runner: Callable[[], object],
) -> None:
    with pytest.raises(ValueError, match="missing") as excinfo:
        runner()

    assert "the registered ones are" in str(excinfo.value)


@pytest.mark.parametrize(
    "runner",
    [
        pytest.param(
            lambda: get_solver_class(LBMSolverConfig.model_construct(type="missing")),
            id="solver",
        ),
        pytest.param(
            lambda: get_collision(
                CollisionConfigBase.model_construct(type="missing"), CPU64
            ),
            id="collision",
        ),
        pytest.param(lambda: get_physics_class("missing"), id="physics class"),
    ],
)
def test_an_unregistered_type_tells_a_plugin_author_how_to_register_one(
    runner: Callable[[], object],
) -> None:
    with pytest.raises((ValueError, KeyError)) as excinfo:
        runner()

    message = str(excinfo.value)
    assert "neurde.plugins" in message
    assert "`plugins:` in configs/config.yaml" in message


def test_the_physics_lookups_refuse_an_unknown_type_in_the_same_words() -> None:
    config = PhysicsBlockConfig.model_construct(type="missing")
    with pytest.raises(ValueError) as built:
        get_physics(
            config,
            logger=NeurdeProcessLog.null("tests.registry"),
            lattice=lattice("D2Q9"),
            context=case_context(compose_case("testing/minimal")),
            solver_family="lbm",
        )
    with pytest.raises(KeyError) as looked_up:
        get_physics_class("missing")

    assert built.value.args[0] == looked_up.value.args[0]


def test_the_default_stabilizer_model_computes_in_the_numeric_of_its_context() -> None:
    context = case_context(compose_case("testing/minimal"))

    model = get_stabilizer(
        None,
        LatticeConfig(type="D2Q9"),
        logger=NeurdeProcessLog.null("tests.registry"),
        context=context,
    )

    assert model.numeric is context.numeric


class ScaledSolverConfig(SolverConfigBase):
    """The solver block of a family that a project adds."""

    type: Literal["scaled_for_test"] = "scaled_for_test"
    factor: float


class ScaledSolver(SurrogateSolver):
    """A solver of the project: it keeps the carrier as it is."""

    @classmethod
    @override
    def model_config_of(cls, run_cfg: SolverRunConfig) -> dict[str, Any]:
        config = narrow(run_cfg.case.solver, ScaledSolverConfig)
        return {"factor": config.factor, "observables": ["density"]}

    @override
    def predict(self, fields: Fields) -> Fields:
        return fields


@pytest.fixture
def scaled_solver() -> Any:
    """Register the project's solver for one test and take it away after."""
    SOLVER_CONFIGS.register(ScaledSolverConfig)
    register_solver("scaled_for_test")(ScaledSolver)
    yield
    del SOLVER_CONFIGS.models["scaled_for_test"]
    del SOLVER_REGISTRY["scaled_for_test"]


@pytest.mark.usefixtures("scaled_solver")
def test_a_solver_that_a_project_registers_is_what_a_case_names() -> None:
    run_cfg = compose_case(
        "testing/minimal_compressible",
        ["++case.solver={type: scaled_for_test, factor: 2.0}"],
    )

    solver = narrow(run_cfg.case.solver, ScaledSolverConfig)
    assert solver.factor == 2.0
    assert get_solver_class(solver) is ScaledSolver
    assert '"factor":2.0' in run_cfg.case.model_dump_json()


@pytest.mark.usefixtures("scaled_solver")
def test_a_solver_that_a_project_registers_is_built_for_the_case() -> None:
    run_cfg = compose_case(
        "testing/minimal_compressible",
        ["++case.solver={type: scaled_for_test, factor: 2.0}"],
    )

    solver = build_solver(
        run_cfg,
        process_config=single_process_config(device=CPU),
        logger=NeurdeProcessLog.null("tests.solver.registry"),
        discretization=run_cfg.case.discretization,
    )

    assert isinstance(solver, ScaledSolver)
    assert solver.model_config["factor"] == 2.0
