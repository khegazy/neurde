# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/config/physics/base.py`: a physics with no equation of state refuses the
inputs that only an equation of state reads."""

from __future__ import annotations

import pytest
from neurde.config.physics.acoustic import AcousticParameters
from neurde.config.physics.base import BaseParameters
from neurde.config.physics.mhd import MhdParameters
from neurde.config.physics.shallow_water import ShallowWaterParameters
from pydantic import ValidationError


@pytest.mark.parametrize(
    ("model_cls", "base"),
    [
        pytest.param(
            MhdParameters,
            {"mach": 0.1, "reynolds": 1e3, "prandtl_m": 1.0},
            id="mhd",
        ),
        pytest.param(
            ShallowWaterParameters,
            {"gravity": 1.0, "reference": {"height": 1.0}},
            id="shallow_water",
        ),
        pytest.param(
            AcousticParameters,
            {
                "kinematic_viscosity": 0.1 / 3.0,
                "reference": {"density": 1.0},
            },
            id="acoustic",
        ),
    ],
)
@pytest.mark.parametrize(
    ("bad_key", "bad_value"), [("molar_mass", 0.029), ("fluid", "air")]
)
def test_isothermal_physics_reject_fluid_gas_constant_inputs(
    model_cls: type[BaseParameters],
    base: dict[str, object],
    bad_key: str,
    bad_value: object,
) -> None:
    """
    ``molar_mass`` / ``fluid`` resolve a physical gas constant, which only the
    compressible equation of state owns.

    The other physics' parameters must refuse them with a message that says why, not
    ignore them or fail with a generic extra-field error.
    """
    model_cls.model_validate(base)

    with pytest.raises(ValidationError, match="may not set"):
        model_cls.model_validate({**base, bad_key: bad_value})


@pytest.mark.parametrize(
    ("model_cls", "base", "names"),
    [
        pytest.param(
            MhdParameters,
            {"mach": 0.1, "reynolds": 1e3, "prandtl_m": 1.0},
            "set R_specific, the lattice gas constant",
            id="mhd",
        ),
        pytest.param(
            ShallowWaterParameters,
            {"gravity": 1.0, "reference": {"height": 1.0}},
            "set R_specific, the lattice gas constant",
            id="shallow_water",
        ),
        pytest.param(
            AcousticParameters,
            {
                "kinematic_viscosity": 0.1 / 3.0,
                "reference": {"density": 1.0},
            },
            "has no gas-constant field",
            id="acoustic",
        ),
    ],
)
def test_the_refusal_names_what_the_physics_has_in_place_of_a_gas_constant(
    model_cls: type[BaseParameters], base: dict[str, object], names: str
) -> None:
    """An ``R_specific`` the physics lacks is not the advice: each message names only
    the field that exists."""
    with pytest.raises(ValidationError) as refusal:
        model_cls.model_validate({**base, "molar_mass": 0.029})

    message = str(refusal.value)
    assert names in message
    assert ("R_specific, the lattice" in message) == (
        "R_specific" in model_cls.model_fields
    )
