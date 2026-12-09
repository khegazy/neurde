# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.config.common.obstacles`: what a continuum IBM block may say."""

from __future__ import annotations

from dataclasses import replace

import pytest
import yaml
from neurde.config.common.obstacles import ContinuumIBMSpec
from neurde.ibm.delta import DELTA_KERNELS, PESKIN_4
from pydantic import ValidationError


@pytest.mark.parametrize(
    "block",
    ["{delta: peskin_4, forcing: direct}", "{delta: peskin_4, markers: surface}"],
)
def test_the_old_forcing_and_markers_keys_are_refused(block: str) -> None:
    (key,) = set(yaml.safe_load(block)) - {"delta"}
    with pytest.raises(ValidationError, match=key):
        ContinuumIBMSpec.model_validate(yaml.safe_load(block))


def test_a_block_without_those_keys_validates() -> None:
    spec = ContinuumIBMSpec.model_validate({"delta": "peskin_4", "interior": "fluid"})
    assert spec.delta == "peskin_4"
    assert "forcing" not in ContinuumIBMSpec.model_fields
    assert "markers" not in ContinuumIBMSpec.model_fields


def test_the_old_wall_flux_key_of_an_ibm_block_is_refused() -> None:
    block = {"thermal": "hybrid_neumann", "wall_flux": 0.5}

    with pytest.raises(ValidationError, match="wall_flux"):
        ContinuumIBMSpec.model_validate(block)


def test_an_ibm_block_states_its_normal_temperature_gradient() -> None:
    spec = ContinuumIBMSpec.model_validate(
        {"thermal": "hybrid_neumann", "wall_temperature_gradient": 0.5}
    )

    assert spec.wall_temperature_gradient == 0.5
    assert "wall_flux" not in ContinuumIBMSpec.model_fields


def test_the_delta_is_checked_against_the_registry_as_it_is_now() -> None:
    DELTA_KERNELS["peskin_4_copy"] = replace(PESKIN_4, name="peskin_4_copy")
    try:
        assert ContinuumIBMSpec(delta="peskin_4_copy").delta == "peskin_4_copy"
    finally:
        del DELTA_KERNELS["peskin_4_copy"]

    with pytest.raises(ValidationError, match="known kernels: .*peskin_4, ") as error:
        ContinuumIBMSpec(delta="peskin_4_copy")
    assert "peskin_4_copy" in str(error.value)
