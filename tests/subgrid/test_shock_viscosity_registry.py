# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A sensor that a project registers is what ``case.subgrid.shock`` names.

The config registers with ``SHOCK_VISCOSITY_CONFIGS`` and the class with
``register_shock_viscosity``. Both steps, the lattice and the finite-volume one, find
the class by the ``type`` of the block.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import pytest
import torch
from neurde.config.components.subgrid import (
    SHOCK_VISCOSITY_CONFIGS,
    ShockViscosityConfigBase,
    SubgridConfig,
)
from neurde.obstacles.case_obstacles import NO_OBSTACLES
from neurde.solver.lbm.subgrid.shock import ShockViscosity
from neurde.subgrid.base_shock_viscosity import ShockViscositySensor
from neurde.subgrid.shock_registry import (
    SHOCK_VISCOSITY_REGISTRY,
    register_shock_viscosity,
)
from pydantic import ValidationError
from tests.support.assertions import narrow
from tests.support.contexts import CPU64
from tests.support.fields import uniform_fields
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.sensor_fields import TAU, N, carrier, field
from tests.support.solvers import fresh_solver_for, solver_default_dtype


class ScaledSensorConfig(ShockViscosityConfigBase):
    """The block of a sensor that a project adds: a viscosity times the density."""

    type: Literal["scaled_for_test"] = "scaled_for_test"
    factor: float


class ScaledSensor(ShockViscositySensor[ScaledSensorConfig]):
    def viscosity(
        self,
        observables: Mapping[str, torch.Tensor],
        *,
        mass_observable: str,
        pressure: torch.Tensor,
        spacings: Sequence[float],
        periodic: Sequence[bool],
        dt: float | torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        del pressure, spacings, periodic, dt, eps
        return self.config.factor * observables[mass_observable]


@pytest.fixture
def scaled_sensor() -> Any:
    """Register the project's sensor for one test and take it away after."""
    SHOCK_VISCOSITY_CONFIGS.register(ScaledSensorConfig)
    register_shock_viscosity("scaled_for_test")(ScaledSensor)
    yield
    del SHOCK_VISCOSITY_CONFIGS.models["scaled_for_test"]
    del SHOCK_VISCOSITY_REGISTRY["scaled_for_test"]


@pytest.mark.usefixtures("scaled_sensor")
def test_a_sensor_that_a_project_registers_is_what_a_case_names() -> None:
    subgrid = SubgridConfig.model_validate(
        {"shock": {"type": "scaled_for_test", "factor": 3.0}}
    )

    assert isinstance(subgrid.shock, ScaledSensorConfig)
    assert subgrid.shock.factor == 3.0
    assert '"factor":3.0' in subgrid.model_dump_json()


def test_a_sensor_that_no_project_registers_is_refused() -> None:
    with pytest.raises(ValidationError, match="scaled_for_test"):
        SubgridConfig.model_validate(
            {"shock": {"type": "scaled_for_test", "factor": 3.0}}
        )


@pytest.mark.usefixtures("scaled_sensor")
def test_a_sensor_that_a_project_registers_adds_its_time_to_the_lattice_step() -> None:
    config = narrow(
        SubgridConfig.model_validate(
            {"shock": {"type": "scaled_for_test", "factor": 3.0}}
        ).shock,
        ScaledSensorConfig,
    )
    closure = ShockViscosity(
        config,
        CPU64,
        dimension=2,
        mass_observable="density",
        pressure=lambda observables: observables["pressure"],
    )
    closure.require_domain(
        periodic_axes=frozenset(), obstacles=NO_OBSTACLES, decomposed=False
    )
    pressure = field(torch.full((N, N), 2.0))
    fields = carrier(pressure, density=1.5)

    time = closure(fields, dist_label="F", time_scale=fields.mesoscopic["time_scale"])

    torch.testing.assert_close(time, torch.full_like(time, TAU + 3.0 * 1.5 / 2.0))


@pytest.mark.usefixtures("scaled_sensor")
def test_a_sensor_that_a_project_registers_adds_its_time_to_the_finite_volume_step() -> (
    None
):
    solver = fresh_solver_for(
        "sod/default",
        "+case.subgrid.shock={type: scaled_for_test, factor: 3.0}",
    )
    collision = finite_volume_solver(solver).collision
    with torch.no_grad(), solver_default_dtype(solver):
        fields = uniform_fields(solver)
        physics = collision.kinetics.physics
        pressure = physics.get_pressure(fields.observables)
        added = collision.added_time(fields, 0.1)

    assert added is not None
    torch.testing.assert_close(added, 3.0 * fields.observables["density"] / pressure)
