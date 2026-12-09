# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The transport policy the composed finite-volume cases carry
(`neurde/config/finite_volume_policy_models.py`).

Each case selects its recipe through ``defaults: [/solver: finite_volume_...]``; composing
the case is the way to read what the YAML says.
"""

from __future__ import annotations

from neurde.config.components.solver import FiniteVolumeSolverConfig
from neurde.config.finite_volume_policy_models import (
    DugksTransportConfig,
    SemiLagrangianTransportConfig,
)
from tests.support.cases import compose_case, solver_config_of


def dugks_transport_of(case: str) -> DugksTransportConfig:
    run_cfg = compose_case(case)
    transport = solver_config_of(run_cfg, FiniteVolumeSolverConfig).transport
    assert isinstance(transport, DugksTransportConfig)
    return transport


def test_the_benchmark_recipe_is_the_tuned_one() -> None:
    case = "sod/default"
    transport = dugks_transport_of(case)

    assert transport.reconstruction.muscl is True
    assert transport.reconstruction.limiter == "van_leer"
    assert transport.face_pc.temperature_average == "sqrt"
    run_cfg = compose_case(case)
    assert not solver_config_of(run_cfg, FiniteVolumeSolverConfig).stabilizer_telemetry


def test_the_semi_lagrangian_preset_composes_to_its_own_transport() -> None:
    run_cfg = compose_case("testing/finite_volume_sl_periodic")

    transport = solver_config_of(run_cfg, FiniteVolumeSolverConfig).transport

    assert isinstance(transport, SemiLagrangianTransportConfig)
    assert transport.limiter == "none"
