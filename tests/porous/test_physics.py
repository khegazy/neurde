# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/porous/physics.py`: the porous variant of a physics.

A physics knows nothing of a medium. The solver builds the variant of its physics class when
the case states a ``porous_medium``, and refuses a physics that has none.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from neurde.physics_schemes.registry import get_physics_family
from neurde.porous.physics import (
    POROUS_PHYSICS,
    has_porous_family,
    porous_capability,
    porous_family,
)
from neurde.porous.schemes.weakly_compressible_isothermal_fluids import (
    PorousWeaklyCompressibleIsothermalFluids,
)
from neurde.solver.lbm.physics.weakly_compressible_isothermal_fluids import (
    LBMWeaklyCompressibleIsothermalFluids,
)
from tests.support.assertions import narrow
from tests.support.physics import physics_for

if TYPE_CHECKING:
    from neurde.kinetic.populations import SolverFamily

WCIF = "weakly_compressible_isothermal_fluids"


def test_the_porous_variant_of_a_family_class_has_its_name_and_extends_it() -> None:
    physics_class = get_physics_family(WCIF, "lbm")

    variant = porous_family(physics_class)

    assert issubclass(variant, physics_class)
    assert issubclass(variant, POROUS_PHYSICS[WCIF])
    assert variant.__name__ == physics_class.__name__
    assert variant.solver_family == physics_class.solver_family
    assert porous_family(physics_class) is variant


@pytest.mark.parametrize("solver_family", ["lbm", "finite_volume"])
def test_a_family_class_has_a_variant_for_each_family_it_declares(
    solver_family: SolverFamily,
) -> None:
    physics_class = get_physics_family(WCIF, solver_family)

    assert has_porous_family(physics_class)
    assert issubclass(porous_family(physics_class), porous_capability(physics_class))


@pytest.mark.parametrize(
    "physics_type",
    ["acoustic", "compressible_mhd", "mhd"],
)
def test_a_physics_with_no_variant_is_refused_with_the_physics_that_have_one(
    physics_type: str,
) -> None:
    physics_class = get_physics_family(physics_type, "lbm")

    assert not has_porous_family(physics_class)
    with pytest.raises(
        ValueError, match=f"{physics_class.__name__} has no porous variant.*{WCIF}"
    ):
        porous_family(physics_class)


def test_a_variant_serves_the_solver_families_that_its_capabilities_name() -> None:
    """Shallow water, the compressible gas and the isothermal fluid have a variant for
    the finite-volume step and for the lattice step."""
    for physics_type in ("shallow_water", "compressible_fluids", WCIF):
        assert has_porous_family(get_physics_family(physics_type, "finite_volume"))
        assert has_porous_family(get_physics_family(physics_type, "lbm"))


def test_a_physics_has_no_porous_attribute_of_its_own() -> None:
    clear = get_physics_family(WCIF, "lbm")

    assert not hasattr(clear, "wall_force")
    assert not hasattr(clear, "pore_variables")


def test_the_pressure_in_a_medium_is_the_fluids_and_the_pore_variables_invert() -> None:
    """The cells hold the mass ``eps rho`` and the recorded pressure is the fluid's,
    ``c_s^2 (rho - rho_0)`` of ``rho = mass / eps``. A fluid at a uniform pressure ``p``
    has the mass ``eps (rho_0 + p / c_s^2)`` and records ``p`` in every cell. A case states
    the superficial density ``rho_0 + eps p / c_s^2``, and the pore variables are its map."""
    variant = porous_family(LBMWeaklyCompressibleIsothermalFluids)
    physics = narrow(
        physics_for(variant, {"reynolds": 100.0, "mach": 0.1}),
        PorousWeaklyCompressibleIsothermalFluids,
    )
    cs2 = physics.physics_parameters.fluid_sound_speed**2
    porosity = torch.linspace(0.3, 1.0, 8, dtype=torch.float64)
    uniform = 4e-4
    mass = porosity * (1.0 + uniform / cs2)

    recorded = physics.get_pressure({"density": mass, "porosity": porosity})

    torch.testing.assert_close(recorded, torch.full_like(mass, uniform))
    stated, _ = physics.superficial_variables(mass, torch.zeros_like(mass), porosity)
    torch.testing.assert_close(
        stated, 1.0 + porosity * uniform / cs2, rtol=1e-14, atol=0.0
    )
    back, _ = physics.pore_variables(stated, torch.zeros_like(mass), porosity)
    torch.testing.assert_close(back, mass, rtol=1e-14, atol=0.0)
    torch.testing.assert_close(
        physics.get_pressure({"density": mass}), cs2 * (mass - 1.0)
    )
