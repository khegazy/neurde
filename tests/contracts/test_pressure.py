# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The word pressure names four things (`neurde/physics_schemes/base/pressure.py`), and a
component that reads the wrong one is wrong without an error.

* Every physics states what its recorded ``pressure`` is (`PressureConvention`): a class that
  omits it is refused at registration, and it records a pressure exactly when the
  convention is not ``NONE``.
* A quantity that divides by pressure or takes ratios of it reads `get_pressure` of a
  physics whose convention is ``ABSOLUTE``, the pressure of a gas, which is positive; a
  physics with another convention is refused at build.
* The LBM edges that read the recorded ``pressure`` observable by name are listed below
  with why. The list only shrinks: a file that no longer reads it must leave it.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import neurde
import neurde.physics_schemes.plugins  # noqa: F401  (populates PHYSICS_REGISTRY)
import pytest
import torch
from neurde.physics_schemes.base.physics import BasePhysics
from neurde.physics_schemes.base.pressure import PressureConvention
from neurde.physics_schemes.registry import PHYSICS_REGISTRY, register_physics
from neurde.simulation.access import kinetic_solver_of
from tests.physics_schemes.test_physics_contract import CASE_OF
from tests.support.solvers import solver_for

ROOT = Path(neurde.__file__).parent
SCANNED = (
    "solver/lbm",
    "solver/base",
    "equilibrium_closures",
    "calculators",
    "simulation",
    "runtime",
)
PHYSICS_OF_THE_FAMILY = ROOT / "solver/lbm/physics"
"""The physics classes of the family: the physics reads its own pressure."""
ALLOWED: dict[str, str] = {
    "calculators/macroscopic.py": (
        "the MHD regime numbers of a gas, whose recorded pressure is the gas pressure"
    ),
    "equilibrium_closures/numeric/linear_flux.py": (
        "the momentum and energy flux closures of compressible MHD, which add the "
        "magnetic pressure to the gas pressure the physics records"
    ),
    "solver/lbm/boundaries/domain/pressure_outlet.py": (
        "the pressure a face prescribes: authored absolute, taken into the units the "
        "physics records by the solver's `scalar_to` and the density it asks for by "
        "the physics' `get_density`"
    ),
    "solver/lbm/continuum_ibm_manager.py": (
        "refreshes the recorded pressure from the observables it just changed, through the "
        "physics' `get_pressure`"
    ),
    "runtime/control/monitors.py": (
        "an alarm on `pressure` reports the recorded one, and the density times the "
        "temperature where a physics records none"
    ),
}
EXPECTED_ABSOLUTE = {
    "compressible_fluids",
    "compressible_mhd",
}


def names_pressure(path: Path) -> bool:
    return any(
        isinstance(node, ast.Constant) and node.value == "pressure"
        for node in ast.walk(ast.parse(path.read_text()))
    )


def test_a_physics_must_state_its_pressure_convention() -> None:
    with pytest.raises(ValueError, match="pressure_convention"):

        @register_physics("pressure_contract_probe")
        class _Undeclared(BasePhysics[Any]):
            pass

    assert "pressure_contract_probe" not in PHYSICS_REGISTRY


@pytest.mark.parametrize("name", sorted(PHYSICS_REGISTRY))
def test_a_physics_records_a_pressure_exactly_when_it_states_one(name: str) -> None:
    physics_cls = PHYSICS_REGISTRY[name]
    convention = physics_cls.pressure_convention

    assert isinstance(convention, PressureConvention)
    records = any(variable.name == "pressure" for variable in physics_cls.variables(2))
    assert records == (convention is not PressureConvention.NONE)


def test_the_physics_with_an_absolute_pressure_are_the_gases() -> None:
    have = {
        name
        for name, cls in PHYSICS_REGISTRY.items()
        if cls.pressure_convention is PressureConvention.ABSOLUTE
    }

    assert have == EXPECTED_ABSOLUTE


@pytest.mark.parametrize("name", sorted(EXPECTED_ABSOLUTE))
def test_the_absolute_pressure_of_a_gas_is_positive(name: str) -> None:
    physics = kinetic_solver_of(solver_for(CASE_OF[name])).physics
    density = torch.tensor([0.9, 1.0, 1.3], dtype=torch.float64)
    observables = {
        "density": density,
        "temperature": torch.full_like(density, 0.3),
        "pressure": torch.full_like(density, 0.3),
    }
    if name != "compressible_mhd":
        observables["pressure"] = physics.get_pressure(observables)

    assert bool((physics.get_pressure(observables) > 0).all())


@pytest.mark.parametrize(
    "name",
    ["acoustic", "shallow_water", "mhd", "weakly_compressible_isothermal_fluids"],
)
def test_a_ratio_of_pressures_is_refused_on_a_physics_without_an_absolute_one(
    name: str,
) -> None:
    case = CASE_OF[name]
    with pytest.raises(ValueError, match="pressure of a gas"):
        solver_for(
            case,
            "collision@case.collision=entropic/numeric/newton",
            "+subgrid/shock@case.subgrid.shock=pressure_sensor",
        )


def test_what_reads_the_recorded_pressure_by_name_is_listed() -> None:
    found = {
        str(path.relative_to(ROOT))
        for directory in SCANNED
        for path in (ROOT / directory).rglob("*.py")
        if PHYSICS_OF_THE_FAMILY not in path.parents and names_pressure(path)
    }

    assert found == set(ALLOWED), (
        "a module that names the recorded `pressure` must ask the physics "
        "(`get_pressure`) or be listed "
        f"here with why: new {sorted(found - set(ALLOWED))}, "
        f"no longer {sorted(set(ALLOWED) - found)}"
    )
