# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/physics_schemes/common/isothermal.py`: the constant temperature a physics
pins."""

from __future__ import annotations

import pytest
import torch
from neurde.physics_schemes.common.isothermal import constant_temperature
from neurde.physics_schemes.weakly_compressible_isothermal_fluids.physics import (
    WeaklyCompressibleIsothermalFluids,
)
from tests.support.physics import physics_for
from tests.support.solvers import compressible_physics, solver_for


def test_a_physics_that_pins_a_temperature_hands_it_out_one_per_sample() -> None:
    pinned = physics_for(
        WeaklyCompressibleIsothermalFluids, {"reynolds": 100.0, "mach": 0.1}
    )
    like = torch.ones(3, 1, 4, 4)

    temperature = constant_temperature(pinned, like)

    assert temperature.shape == (3, 1, 1, 1)
    assert torch.equal(temperature, pinned.constant_temperature(like))


def test_a_physics_that_solves_for_temperature_has_no_constant_one() -> None:
    solved = compressible_physics(solver_for("testing/minimal_compressible"))

    with pytest.raises(TypeError, match="no constant temperature"):
        constant_temperature(solved, torch.ones(1, 1, 4, 4))
