# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/physics_schemes/compressible_fluids/parameters.py`: the freestream the
parameters close."""

from __future__ import annotations

import pytest
from hypothesis import given
from neurde.physics_schemes.compressible_fluids.parameters import (
    CompressibleFluidsPhysicsParameters,
    CompressibleReferenceState,
)
from tests.support import strategies as st_k
from tests.support.assertions import present
from tests.support.contexts import CPU64


@pytest.mark.property
@given(state=st_k.freestream_states())
def test_freestream_properties_reproduce_the_closure(
    state: st_k.FreestreamState,
) -> None:
    """Ideal-gas freestream speeds: ``c0 = sqrt(gamma R T0)`` and ``u = Ma c0``."""
    gas_constant = 1.0
    sound_speed = (state.specific_heat_ratio * gas_constant * state.temperature) ** 0.5
    parameters = CompressibleFluidsPhysicsParameters(
        reference=CompressibleReferenceState(
            temperature=CPU64.tensor(state.temperature)
        ),
        specific_heat_ratio=CPU64.tensor(state.specific_heat_ratio),
        R_specific=CPU64.tensor(gas_constant),
        prandtl=CPU64.tensor(0.71),
        dynamic_viscosity=CPU64.tensor(1.0),
        mach=CPU64.tensor(state.mach),
    )

    assert float(present(parameters.fluid_sound_speed)) == pytest.approx(
        sound_speed, rel=1e-14
    )
    assert float(present(parameters.velocity_init)) == pytest.approx(
        state.mach * sound_speed, rel=1e-14
    )
