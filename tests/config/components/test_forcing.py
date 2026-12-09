# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Mechanical forcing-term config (neurde/config/components/forcing.py)."""

from __future__ import annotations

import math

import pytest
from neurde.config.components.forcing import (
    ForcingTermConfig,
    LinearForcingTermConfig,
    RandomModesForcingTermConfig,
)
from neurde.config.physics.mhd import MhdPhysicsConfig
from neurde.config.physics.shallow_water import ShallowWaterPhysicsConfig
from neurde.config.physics.weakly_compressible_isothermal_fluids import (
    WeaklyCompressiblePhysicsConfig,
)
from pydantic import TypeAdapter, ValidationError
from tests.support.assertions import present

LINEAR = {"type": "linear", "rate": 0.25}
RANDOM_MODES = {
    "type": "random_modes",
    "seed": 31,
    "correlation_time": 0.7,
    "variance": 0.04,
    "maximum_mode": 2,
}


def test_linear_forcing_config_is_shared_by_supported_physics() -> None:
    weak = WeaklyCompressiblePhysicsConfig.model_validate(
        {"type": "weakly_compressible_isothermal_fluids", "forcing_term": LINEAR}
    )
    mhd = MhdPhysicsConfig.model_validate({"type": "mhd", "forcing_term": LINEAR})
    shallow = ShallowWaterPhysicsConfig.model_validate(
        {"type": "shallow_water", "forcing_term": LINEAR}
    )

    assert weak.forcing_term == mhd.forcing_term == shallow.forcing_term
    assert present(weak.forcing_term).type == "linear"


def test_forcing_union_discriminates_on_type() -> None:
    adapter = TypeAdapter(ForcingTermConfig)

    assert isinstance(adapter.validate_python(LINEAR), LinearForcingTermConfig)
    assert isinstance(
        adapter.validate_python(RANDOM_MODES), RandomModesForcingTermConfig
    )


@pytest.mark.parametrize(
    "rate", [-0.1, 0.0, math.inf, math.nan], ids=["negative", "zero", "inf", "nan"]
)
def test_linear_config_rejects_invalid_rates(rate: float) -> None:
    with pytest.raises(ValidationError):
        LinearForcingTermConfig(type="linear", rate=rate)


def test_linear_config_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        LinearForcingTermConfig.model_validate({**LINEAR, "acceleration": [1.0, 0.0]})


def test_linear_config_requires_target_for_adaptive_policy() -> None:
    with pytest.raises(ValidationError, match="target_kinetic_energy or target_u_rms"):
        LinearForcingTermConfig(type="linear", rate=0.1, rate_policy="k_feedback")


def test_linear_config_accepts_target_u_rms_for_adaptive_policy() -> None:
    config = LinearForcingTermConfig(
        type="linear",
        rate=0.1,
        rate_policy="bassenne",
        target_u_rms=0.03,
        gain=6.7,
    )

    assert config.target_u_rms == 0.03
