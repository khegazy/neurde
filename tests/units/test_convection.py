# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/units/convection.py` and `neurde/solver/base/convection_reference.py`: the
convective time a rollout records, ``time_convection = steps / convection_time_ref``
(crossings of the longest domain axis at a reference speed).

The reference speed comes from ONE resolver returning a PHYSICAL value
(``docs/units/time-channels.qmd``, “Time channels”): the ``convection_velocity`` selector (a
number or a name), else ``velocity_init`` when the physics defines it, else the physics'
reference wave speed. It lives in ``parameters`` so it rides the same physical -> lattice
normalization as every other parameter; the frame tests below pin that a lattice-native
speed and a physically authored one land on the same lattice value, and that none is
normalized twice.
"""

from __future__ import annotations

import logging
import math

import pytest
from neurde.config.tagged_unions import validate_physics_config
from neurde.constants import LATTICE_VELOCITY_EXISTENCE_BOUND
from neurde.logging import NeurdeProcessLog
from neurde.physics_schemes.acoustic.physics import Acoustic
from neurde.physics_schemes.compressible_fluids.physics import CompressibleFluids
from neurde.physics_schemes.mhd.physics import MHD
from neurde.physics_schemes.shallow_water.physics import ShallowWater
from neurde.physics_schemes.weakly_compressible_isothermal_fluids.physics import (
    WeaklyCompressibleIsothermalFluids,
)
from neurde.units.convection import resolve_physics_convection_velocity_at_compose
from tests.support.assertions import present
from tests.support.cases import physics_config_for
from tests.support.physics import (
    convection_reference,
    enter_solver_units,
    lattice,
    physics_for,
)
from tests.support.units import physics_table

# Deliberately NON-SQUARE so the max-over-axes characteristic length is distinguishable
# from grid[0] / grid[1] (the old per-physics choices).
GRID = (16, 48)
GRID_MAX = 48.0
LOGGER = "tests.convection"

WEAKLY_COMPRESSIBLE = {"reynolds": 100.0, "mach": 0.1}
SHALLOW_WATER = {
    "gravity": 9.81,
    "Fr": 0.3,
    "reynolds": 100.0,
}
SHALLOW_WATER_REFERENCE = {"height": 1.0}
MHD_PARAMETERS = {"mach": 0.1, "reynolds": 100.0, "prandtl_m": 1.0}
MHD_REFERENCE = {"density": 1.0}
COMPRESSIBLE = {
    "prandtl": 0.71,
    "specific_heat_ratio": 1.4,
    "dynamic_viscosity": 0.1,
    "R_specific": 1.0,
}
ACOUSTIC = {"kinematic_viscosity": 0.1 / 3.0}
ACOUSTIC_REFERENCE = {"density": 1.0}
INITIAL_CONDITIONS = {"height": 1.0, "epsilon": 0.05}


def _si_frame(physics_cls, *, dx: float = 1.0e-3, dt: float = 2.0e-2, dim: int = 2):
    """The units an SI run of *physics_cls* sees on this grid."""
    return physics_table(
        physics_cls,
        D=dim,
        scales={"length": dx, "time": dt, "temperature": 1.0, "mass": dx**dim},
        system="SI",
    )


def _speed_and_time(physics_cls, parameters, **kwargs):
    physics = physics_for(physics_cls, parameters, grid=GRID, **kwargs)
    convection = convection_reference(physics)
    return (
        physics,
        float(present(convection.convection_velocity_ref)),
        float(present(convection.convection_time_ref)),
    )


# -------------------- per-physics defaults: velocity_init, then c_ref ---------- #


@pytest.mark.parametrize(
    ("physics_cls", "parameters", "sections", "expected_speed"),
    [
        pytest.param(
            WeaklyCompressibleIsothermalFluids,
            WEAKLY_COMPRESSIBLE,
            {},
            0.1 * math.sqrt(1.0 / 3.0),
            id="weakly-compressible: mach*cs",
        ),
        pytest.param(
            ShallowWater,
            SHALLOW_WATER,
            {"reference": SHALLOW_WATER_REFERENCE},
            0.3 * math.sqrt(9.81 * 1.0),
            id="shallow-water: Fr*celerity",
        ),
        pytest.param(
            MHD,
            MHD_PARAMETERS,
            {"reference": MHD_REFERENCE},
            0.1 * math.sqrt(1.0 / 3.0),
            id="mhd: mach*cs",
        ),
    ],
)
def test_the_default_speed_is_velocity_init_when_the_physics_defines_it(
    physics_cls, parameters, sections, expected_speed
) -> None:
    """``velocity_init`` exists, so it wins over the c_ref fallback."""
    physics, speed, time_ref = _speed_and_time(physics_cls, parameters, **sections)

    assert float(physics.physics_parameters.velocity_init) == pytest.approx(
        expected_speed
    )
    assert speed == pytest.approx(expected_speed)
    assert time_ref == pytest.approx(GRID_MAX / expected_speed)


def test_mhd_stores_its_sound_speed_so_it_can_be_selected_by_name() -> None:
    physics = physics_for(MHD, MHD_PARAMETERS, reference=MHD_REFERENCE)

    assert float(physics.physics_parameters.fluid_sound_speed) == pytest.approx(
        math.sqrt(1.0 / 3.0)
    )


def test_compressible_falls_back_to_the_sound_speed() -> None:
    """Compressible defines no velocity_init, so the c_ref fallback ``sqrt(gamma R
    theta_0)`` applies: it replaced a bare cell count that carried no velocity at
    all."""
    physics, speed, time_ref = _speed_and_time(CompressibleFluids, COMPRESSIBLE)

    c_ref = math.sqrt(1.4 * 1.0 * lattice("D2Q9").reference_temperature)
    assert getattr(physics.physics_parameters, "velocity_init", None) is None
    assert speed == pytest.approx(c_ref)
    assert time_ref == pytest.approx(GRID_MAX / c_ref)


def test_compressible_uses_the_case_reference_velocity_when_it_defines_one() -> None:
    parameters = {
        **COMPRESSIBLE,
        "reference": {"density": 1.0, "temperature": 1.0, "velocity": 0.05},
    }

    _, speed, time_ref = _speed_and_time(CompressibleFluids, parameters)

    assert speed == pytest.approx(0.05)
    assert time_ref == pytest.approx(GRID_MAX / 0.05)


def test_acoustic_counts_sound_crossings_of_the_longest_axis() -> None:
    """Acoustic has no velocity_init: the default is the lattice's sound speed."""
    velocity_set = lattice("D2Q16")
    _, speed, time_ref = _speed_and_time(
        Acoustic,
        ACOUSTIC,
        velocity_set=velocity_set,
        reference=ACOUSTIC_REFERENCE,
    )

    assert speed == pytest.approx(velocity_set.reference_sound_speed)
    assert time_ref == pytest.approx(GRID_MAX / velocity_set.reference_sound_speed)


def test_the_time_reference_uses_the_longest_axis_in_either_orientation() -> None:
    """``max(spatial_grid)``, not ``grid[0]`` or ``grid[1]``."""
    tall = physics_for(
        WeaklyCompressibleIsothermalFluids, WEAKLY_COMPRESSIBLE, grid=(16, 48)
    )
    wide = physics_for(
        WeaklyCompressibleIsothermalFluids, WEAKLY_COMPRESSIBLE, grid=(48, 16)
    )

    assert float(
        present(convection_reference(tall).convection_time_ref)
    ) == pytest.approx(float(present(convection_reference(wide).convection_time_ref)))


def test_both_references_are_resolved_onto_the_convection_reference() -> None:
    convection = convection_reference(
        physics_for(WeaklyCompressibleIsothermalFluids, WEAKLY_COMPRESSIBLE, grid=GRID)
    )

    assert present(convection.convection_velocity_ref) is not None
    assert present(convection.convection_time_ref) is not None


# --------------------- the ``convection_velocity`` selector ------------------- #


def test_a_numeric_selector_wins() -> None:
    _, speed, time_ref = _speed_and_time(
        WeaklyCompressibleIsothermalFluids,
        {**WEAKLY_COMPRESSIBLE, "convection_velocity": 0.25},
    )

    assert speed == pytest.approx(0.25)
    assert time_ref == pytest.approx(GRID_MAX / 0.25)


def test_a_name_selector_resolves_a_system_parameter() -> None:
    _, speed, _ = _speed_and_time(
        CompressibleFluids,
        {**COMPRESSIBLE, "mach": 0.08, "convection_velocity": "mach"},
    )

    assert speed == pytest.approx(0.08)


def _closed_by_compose(
    physics_cls, parameters, *, initial_conditions, boundaries, **sections
):
    """The physics config after compose has resolved a name/dotted-path selector."""
    config = physics_config_for(physics_cls, parameters=parameters, **sections)
    resolve_physics_convection_velocity_at_compose(
        config,
        case_initial_conditions=initial_conditions,
        boundary_conditions=boundaries,
    )
    return validate_physics_config(config)


def test_a_name_selector_resolves_an_initial_condition_dotted_path() -> None:
    """Config-authored IC values are PHYSICAL; compose resolves dotted IC paths."""
    config = _closed_by_compose(
        ShallowWater,
        {**SHALLOW_WATER, "convection_velocity": "initial_conditions.inflow_speed"},
        initial_conditions={**INITIAL_CONDITIONS, "inflow_speed": 2.5},
        boundaries=None,
        reference=SHALLOW_WATER_REFERENCE,
    )

    physics = physics_for(ShallowWater, {}, config=config, grid=GRID)

    assert float(
        present(convection_reference(physics).convection_velocity_ref)
    ) == pytest.approx(2.5)


def test_a_name_selector_resolves_a_boundary_condition_dotted_path() -> None:
    config = _closed_by_compose(
        WeaklyCompressibleIsothermalFluids,
        {
            **WEAKLY_COMPRESSIBLE,
            "convection_velocity": "boundary_conditions.Inlet.velocity",
        },
        initial_conditions=None,
        boundaries={"Inlet": {"velocity": 0.03}},
    )

    physics = physics_for(
        WeaklyCompressibleIsothermalFluids, {}, config=config, grid=GRID
    )

    assert float(
        present(convection_reference(physics).convection_velocity_ref)
    ) == pytest.approx(0.03)


def test_a_bare_name_search_reaches_a_nested_boundary_block() -> None:
    config = _closed_by_compose(
        WeaklyCompressibleIsothermalFluids,
        {**WEAKLY_COMPRESSIBLE, "convection_velocity": "inlet_speed"},
        initial_conditions=None,
        boundaries={"Inlet": {"nested": {"inlet_speed": 0.07}}},
    )

    physics = physics_for(
        WeaklyCompressibleIsothermalFluids, {}, config=config, grid=GRID
    )

    assert float(
        present(convection_reference(physics).convection_velocity_ref)
    ) == pytest.approx(0.07)


def test_an_unknown_name_raises_listing_what_is_available() -> None:
    physics = physics_for(
        WeaklyCompressibleIsothermalFluids,
        {**WEAKLY_COMPRESSIBLE, "convection_velocity": "nope"},
    )

    with pytest.raises(KeyError, match="convection_velocity name 'nope'"):
        convection_reference(physics)


def test_a_non_positive_speed_raises() -> None:
    physics = physics_for(
        WeaklyCompressibleIsothermalFluids,
        {**WEAKLY_COMPRESSIBLE, "convection_velocity": 0.0},
    )

    with pytest.raises(ValueError, match="must be a positive scalar"):
        convection_reference(physics)


# --------------------------- the frame contract ------------------------------ #


def test_a_lattice_native_name_is_converted_then_divided_back() -> None:
    """A lattice-native name (weakly compressible ``fluid_sound_speed``) is stored
    PHYSICAL (x C_u) in the construction pass and divided back by C_u in the lattice
    pass, landing on the lattice value it started from."""
    units = _si_frame(WeaklyCompressibleIsothermalFluids)
    c_u = present(units["velocity"].factor)
    physics = physics_for(
        WeaklyCompressibleIsothermalFluids,
        {**WEAKLY_COMPRESSIBLE, "convection_velocity": "fluid_sound_speed"},
        table=units,
        grid=GRID,
    )
    convection = convection_reference(physics)
    sound_speed = math.sqrt(1.0 / 3.0)

    assert convection.physical_carries()["convection_velocity_ref"] == pytest.approx(
        sound_speed * c_u
    )
    enter_solver_units(physics, convection)
    assert float(present(convection.convection_velocity_ref)) == pytest.approx(
        sound_speed, rel=1e-15
    )
    assert float(present(convection.convection_time_ref)) == pytest.approx(
        GRID_MAX / sound_speed, rel=1e-15
    )


def test_a_physical_ic_speed_reaches_the_same_lattice_value_as_the_lattice_run() -> (
    None
):
    """An IC-sourced (physical) speed under SI yields the same lattice-frame
    ``convection_time_ref`` as the equivalent lattice run."""
    units = _si_frame(ShallowWater)
    lattice_speed = 0.05

    def shallow_water(inflow_speed: float, **kwargs):
        config = _closed_by_compose(
            ShallowWater,
            {**SHALLOW_WATER, "convection_velocity": "initial_conditions.inflow_speed"},
            initial_conditions={**INITIAL_CONDITIONS, "inflow_speed": inflow_speed},
            boundaries=None,
            reference=SHALLOW_WATER_REFERENCE,
        )
        return physics_for(ShallowWater, {}, config=config, grid=GRID, **kwargs)

    si = shallow_water(lattice_speed * present(units["velocity"].factor), table=units)
    si_convection = convection_reference(si)
    enter_solver_units(si, si_convection)
    reference = shallow_water(lattice_speed)

    assert float(present(si_convection.convection_time_ref)) == pytest.approx(
        float(present(convection_reference(reference).convection_time_ref)), rel=1e-12
    )


def test_an_acoustic_ic_speed_is_not_normalized_twice() -> None:
    """Acoustic normalizes its IC dict in place during the LATTICE pass only, so the
    resolver must not apply C_u a second time."""
    units = _si_frame(Acoustic)
    velocity_set = lattice("D2Q16")
    physics = physics_for(
        Acoustic,
        ACOUSTIC,
        velocity_set=velocity_set,
        table=units,
        reference=ACOUSTIC_REFERENCE,
        grid=GRID,
    )

    convection = convection_reference(physics)
    enter_solver_units(physics, convection)

    assert float(present(convection.convection_velocity_ref)) == pytest.approx(
        velocity_set.reference_sound_speed, rel=1e-12
    )


def test_a_speed_above_root_three_warns_of_a_unit_mistake(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A physical speed that skipped normalization cannot be a lattice velocity: no lattice
    supports ``|u| >= sqrt(3)``, the largest link speed."""
    units = _si_frame(WeaklyCompressibleIsothermalFluids, dx=1.0, dt=1.0)  # C_u = 1
    physics = physics_for(
        WeaklyCompressibleIsothermalFluids,
        {**WEAKLY_COMPRESSIBLE, "convection_velocity": 340.0},
        table=units,
        grid=GRID,
        logger=NeurdeProcessLog(LOGGER),
    )
    convection = convection_reference(physics)

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        enter_solver_units(physics, convection)

    assert float(LATTICE_VELOCITY_EXISTENCE_BOUND) == pytest.approx(math.sqrt(3.0))
    assert any(
        "exceeds the lattice existence bound" in record.getMessage()
        for record in caplog.records
    ), "no unit-mistake warning was emitted"
