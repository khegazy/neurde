# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A physics that is not Neurde's: a project plugin registers it and a case names it.

The plugin is a variant of the compressible-fluids physics under a name of its own, which
is what a project that changes one term of an existing physics writes. It is the example
of ``docs/tutorials/plugins.qmd``.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from neurde.config.physics.base import PHYSICS_CONFIGS
from neurde.config.plain import to_plain_dict
from neurde.config.plugins import ensure_package_plugins
from neurde.config.project import PROJECT_ENV
from neurde.config.run_models import SolverRunConfig
from neurde.config.simulation_models import SimulationConfig
from neurde.config.tagged_unions import validate_physics_config
from neurde.initialization.state import initial_state
from neurde.physics_schemes.registry import PHYSICS_FAMILIES, PHYSICS_REGISTRY
from neurde.simulation.access import kinetic_solver_of
from tests.support.library_runs import STEPS, sod_observables, typed_sod_run
from tests.support.projects import make_project
from tests.support.solvers import build_solver

PLUGIN = '''
"""A gas with a name of its own."""

from typing import Literal

from neurde.config.physics.base import PHYSICS_CONFIGS
from neurde.config.physics.compressible_fluids import CompressibleFluidsPhysicsConfig
from neurde.physics_schemes.compressible_fluids.physics import CompressibleFluids
from neurde.physics_schemes.registry import register_physics, register_physics_family
from neurde.solver.lbm.physics.compressible_fluids import LBMCompressibleFluids
from neurde.solver.finite_volume.physics.compressible_fluids import FiniteVolumeCompressibleFluids


@PHYSICS_CONFIGS.register
class MyGasConfig(CompressibleFluidsPhysicsConfig):
    type: Literal["plugin_under_test_gas"] = "plugin_under_test_gas"


@register_physics("plugin_under_test_gas")
class MyGas(CompressibleFluids):
    pass


@register_physics_family("lbm")
class MyGasLBM(MyGas, LBMCompressibleFluids):
    pass


@register_physics_family("finite_volume")
class MyGasFiniteVolume(MyGas, FiniteVolumeCompressibleFluids):
    pass
'''


@pytest.fixture
def project_with_a_gas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Path]:
    root = make_project(tmp_path / "mine")
    (root / "configs" / "config.yaml").write_text(
        "defaults: []\nplugins: [plugin_under_test_gas]\n"
    )
    (root / "plugin_under_test_gas.py").write_text(PLUGIN)
    monkeypatch.setenv(PROJECT_ENV, str(root))
    monkeypatch.setattr(sys, "path", list(sys.path))
    yield root
    PHYSICS_CONFIGS.models.pop("plugin_under_test_gas", None)
    PHYSICS_REGISTRY.pop("plugin_under_test_gas", None)
    PHYSICS_FAMILIES.pop(("plugin_under_test_gas", "lbm"), None)
    PHYSICS_FAMILIES.pop(("plugin_under_test_gas", "finite_volume"), None)
    sys.modules.pop("plugin_under_test_gas", None)


def test_a_case_names_a_physics_that_only_a_project_plugin_registers(
    project_with_a_gas: Path,
) -> None:
    ensure_package_plugins("neurde.physics_schemes")

    config = validate_physics_config(
        {
            "type": "plugin_under_test_gas",
            "parameters": {
                "dimension": 1,
                "specific_heat_ratio": 1.4,
                "dynamic_viscosity": 1e-5,
            },
        }
    )

    assert type(config).__name__ == "MyGasConfig"
    assert PHYSICS_REGISTRY["plugin_under_test_gas"].__name__ == "MyGas"


def my_gas_run() -> SolverRunConfig:
    """The Sod tube of the library tests, with the physics of the plugin."""
    ensure_package_plugins("neurde.physics_schemes")
    sod = typed_sod_run()
    config = sys.modules["plugin_under_test_gas"].MyGasConfig(
        parameters=sod.simulation.physics.parameters
    )
    return SolverRunConfig(
        simulation=sod.simulation.model_copy(update={"physics": config})
    )


def test_the_run_of_a_plugin_physics_steps_like_any_other(
    project_with_a_gas: Path,
) -> None:
    run_cfg = my_gas_run()
    solver, _ = build_solver(run_cfg)

    with torch.no_grad():
        stepped = solver(
            initial_state(solver, run_cfg, sod_observables),
            pred_length=STEPS,
            save_results=False,
        )

    assert type(kinetic_solver_of(solver).physics).__name__ == "MyGasFiniteVolume"
    assert stepped.observables["time_index"] == STEPS
    assert bool(torch.isfinite(stepped.observables["density"]).all())


def test_a_plugin_physics_is_written_out_and_read_back_as_what_it_is(
    project_with_a_gas: Path,
) -> None:
    case = my_gas_run().simulation

    written = to_plain_dict(case)
    read = SimulationConfig.model_validate(written)

    assert written["physics"]["type"] == "plugin_under_test_gas"
    assert written["physics"]["parameters"]["specific_heat_ratio"] == 1.4
    assert type(read.physics).__name__ == "MyGasConfig"
    assert read.physics == case.physics
