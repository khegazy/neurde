# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/physics_schemes/common/viscous.py`: the viscous time of the physics whose
populations relax by the time a viscosity states.

Acoustic, shallow water and weakly compressible each wrote the grid pass, the time scale
and the collision; MHD relaxed two populations by its own copy. They are one mixin now
(MHD's magnetic population an override of ``viscous_times``), and these tests hold all four to
it: the same time, the same floor at the reader and the same startup row. The shallow
water ``hydrostatic`` split takes it over a pressure per unit depth that varies by cell,
which the mixin's hook states.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest
import torch
from neurde.logging import NeurdeProcessLog
from neurde.physics_schemes.acoustic.physics import Acoustic
from neurde.physics_schemes.base.physics import BasePhysics
from neurde.physics_schemes.common.viscous import ViscousPhysics
from neurde.physics_schemes.mhd.physics import MHD
from neurde.physics_schemes.shallow_water.physics import ShallowWater
from neurde.physics_schemes.weakly_compressible_isothermal_fluids.physics import (
    WeaklyCompressibleIsothermalFluids,
)
from neurde.simulation.access import kinetic_solver_of
from tests.support.assertions import log_messages
from tests.support.cases import UNIT_VARIANTS, compose_case
from tests.support.contexts import patch_parameter
from tests.support.fields import initial_fields, observable_fields
from tests.support.finite_volume_solver import finite_volume_solver, invoke_step
from tests.support.physics import physics_for
from tests.support.relaxation import lattice_time_scales
from tests.support.reports import scale_report
from tests.support.solvers import (
    fresh_solver_for,
    solver_default_dtype,
    solver_for,
    solver_units,
)

LOG_NAME = "tests.bgk"
ACOUSTIC_REFERENCE = {"density": 1.0}
SHALLOW_WATER = {"gravity": 9.81, "Fr": 0.3, "reference": {"height": 1.0}}
MHD_REFERENCE = {"reference": {"density": 1.0}}

PHYSICS = [
    pytest.param(
        Acoustic,
        {"kinematic_viscosity": 0.05, "reference": ACOUSTIC_REFERENCE},
        {"kinematic_viscosity": 1e-30, "reference": ACOUSTIC_REFERENCE},
        id="acoustic",
    ),
    pytest.param(
        ShallowWater,
        {**SHALLOW_WATER, "reynolds": 100.0},
        {**SHALLOW_WATER, "kinematic_viscosity": 1e-30},
        id="shallow_water",
    ),
    pytest.param(
        WeaklyCompressibleIsothermalFluids,
        {"reynolds": 100.0, "mach": 0.1},
        {"reynolds": 1e30, "mach": 0.1},
        id="weakly_compressible",
    ),
    pytest.param(
        MHD,
        {"mach": 0.1, "reynolds": 100.0, "prandtl_m": 1.0, **MHD_REFERENCE},
        {
            "mach": 0.1,
            "kinematic_viscosity": 1e-30,
            "magnetic_resistivity": 1e-30,
            **MHD_REFERENCE,
        },
        id="mhd",
    ),
]


@pytest.mark.parametrize(("physics_cls", "parameters", "inviscid"), PHYSICS)
def test_the_time_scale_follows_the_viscosity_the_grid_pass_settles(
    physics_cls: type[BasePhysics[Any]],
    parameters: dict[str, object],
    inviscid: dict[str, object],
) -> None:
    """``tau = 1/2 + nu_l / theta_0``, on the D2Q9 lattice's ``theta_0 = 1/3``."""
    del inviscid
    physics = physics_for(physics_cls, parameters, grid=(16, 16))
    assert isinstance(physics, ViscousPhysics)
    assert physics.kinematic_viscosity_lattice is not None

    nu_l = float(physics.kinematic_viscosity_lattice)

    assert float(physics.get_collision_time_scale()) == pytest.approx(
        0.5 + 3.0 * nu_l, rel=1e-14
    )
    relaxation = physics.viscous_time({}, **physics.lattice_step())
    assert float(relaxation) == pytest.approx(3.0 * nu_l, rel=1e-13)


@pytest.mark.parametrize(("physics_cls", "parameters", "inviscid"), PHYSICS)
def test_a_viscosity_without_a_viscous_time_is_floored_and_startup_says_so(
    physics_cls: type[BasePhysics[Any]],
    parameters: dict[str, object],
    inviscid: dict[str, object],
) -> None:
    """Below ``tau = 1/2`` BGK has no viscosity; the setup builds with ``tau`` just
    above, and the startup checks carry one WARN row for it, only for such a setup."""
    viscous = physics_for(physics_cls, parameters, grid=(16, 16))
    physics = physics_for(physics_cls, inviscid, grid=(16, 16))
    assert isinstance(physics, ViscousPhysics)

    rows = {row.name: row for row in physics.validation_checks(scale_report())}

    assert float(physics.get_collision_time_scale()) == 0.5 + physics.numeric.eps
    assert rows["viscous time"].status == "WARN"
    assert rows["viscous time"].value is not None
    assert rows["viscous time"].value < physics.numeric.eps
    assert "viscous time" not in {
        row.name for row in viscous.validation_checks(scale_report())
    }


def test_a_physical_case_relaxes_at_its_lattice_time_from_the_build() -> None:
    """
    The relaxation time is taken over the viscosity in the solver's units whichever
    units the context is in, outside a rollout's bracket too.

    The Xia case states ``nu = 200 m^2/s`` at 1 m and 0.5 ms, so ``nu_l = 0.1`` and
    ``tau = 0.8`` (its Eq. 34a); read in the case's units it was
    ``1/2 + 200 / theta_0 = 600.5`` until the first rollout settled it again.
    """
    solver = solver_for(
        "acoustic/xia-homogeneous", "case.discretization.spatial.grid=[16,16]"
    )
    physics = kinetic_solver_of(solver).physics
    assert isinstance(physics, ViscousPhysics)

    assert float(physics.get_collision_time_scale()) == pytest.approx(0.8, rel=1e-12)


def test_a_viscous_time_is_taken_over_the_parameters_in_force() -> None:
    """No physics keeps a relaxation time: it is stated from the parameters when asked,
    so a viscosity set in the case's units is the whole of the update. Doubling ``nu``
    doubles the viscous time ``nu_l / theta_0``."""
    solver = fresh_solver_for(
        "acoustic/xia-homogeneous", "case.discretization.spatial.grid=[16,16]"
    )
    physics = kinetic_solver_of(solver).physics
    assert isinstance(physics, ViscousPhysics)

    with solver_units(solver):
        before = physics.get_collision_time_scale() - 0.5
        patch_parameter(solver.context, ("kinematic_viscosity",), 400.0)
        after = physics.get_collision_time_scale() - 0.5

    assert float(before) == pytest.approx(0.3, rel=1e-12)
    assert float(after) == pytest.approx(0.6, rel=1e-12)


def test_a_physics_without_a_lattice_viscosity_refuses_to_hand_one_out() -> None:
    """A compressible case that authors a dynamic viscosity states no kinematic one."""
    physics = kinetic_solver_of(solver_for("testing/minimal_compressible")).physics
    assert physics is not None

    assert physics.kinematic_viscosity_lattice is None
    with pytest.raises(ValueError, match="no lattice kinematic viscosity"):
        physics.require_kinematic_viscosity_lattice()


def test_the_lattice_viscosity_of_a_reynolds_number_is_stated_from_the_grid() -> None:
    """``nu_l = U L / Re`` with ``U = Ma c_s`` and ``L`` the domain's first length (a
    cell is one unit here), stated when asked and not kept."""
    physics = physics_for(
        WeaklyCompressibleIsothermalFluids,
        {"reynolds": 100.0, "mach": 0.1},
        grid=(16, 16),
    )
    sound_speed = physics.lattice.reference_temperature**0.5

    assert float(physics.require_kinematic_viscosity_lattice()) == pytest.approx(
        0.1 * sound_speed * 16 / 100.0, rel=1e-12
    )


REYNOLDS_PHYSICS = [
    pytest.param(
        WeaklyCompressibleIsothermalFluids,
        {"reynolds": 100.0, "mach": 0.1},
        id="weakly_compressible",
    ),
    pytest.param(
        ShallowWater, {**SHALLOW_WATER, "reynolds": 100.0}, id="shallow_water"
    ),
    pytest.param(
        MHD,
        {"mach": 0.1, "reynolds": 100.0, "prandtl_m": 1.0, **MHD_REFERENCE},
        id="mhd",
    ),
]


def with_reynolds_length(parameters: dict[str, Any], length: float) -> dict[str, Any]:
    """*parameters* with ``reference.length`` stated."""
    reference = {**parameters.get("reference", {}), "length": length}
    return {**parameters, "reference": reference}


@pytest.mark.parametrize(("physics_cls", "parameters"), REYNOLDS_PHYSICS)
def test_a_reynolds_number_is_measured_on_the_stated_length_else_the_domain(
    physics_cls: type[ViscousPhysics[Any]], parameters: dict[str, Any]
) -> None:
    """``reference.length`` is the length of ``nu_l = U L / Re``; without it the length
    is the domain's first (16 here), and the viscosity scales with the length it is
    measured on."""
    domain = physics_for(physics_cls, parameters, grid=(16, 16))
    stated = physics_for(
        physics_cls, with_reynolds_length(parameters, 40.0), grid=(16, 16)
    )

    assert float(domain.reynolds_length) == 16.0
    assert float(stated.reynolds_length) == 40.0
    assert float(stated.require_kinematic_viscosity_lattice()) == pytest.approx(
        float(domain.require_kinematic_viscosity_lattice()) * 40.0 / 16.0, rel=1e-14
    )


@pytest.mark.parametrize(("physics_cls", "parameters"), REYNOLDS_PHYSICS)
def test_a_physics_says_the_length_its_reynolds_number_is_measured_on(
    physics_cls: type[ViscousPhysics[Any]],
    parameters: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger=LOG_NAME):
        physics_for(
            physics_cls, parameters, grid=(16, 16), logger=NeurdeProcessLog(LOG_NAME)
        )
        physics_for(
            physics_cls,
            with_reynolds_length(parameters, 40.0),
            grid=(16, 16),
            logger=NeurdeProcessLog(LOG_NAME),
        )

    domain, stated = log_messages(caplog)
    assert (
        "Reynolds number 100 is measured on the first length of the domain, 16"
        in domain
    )
    assert "Reynolds number 100 is measured on reference.length, 40" in stated


def test_a_viscosity_that_is_authored_names_no_reynolds_length(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger=LOG_NAME):
        physics_for(
            Acoustic,
            {"kinematic_viscosity": 0.05, "reference": ACOUSTIC_REFERENCE},
            grid=(16, 16),
            logger=NeurdeProcessLog(LOG_NAME),
        )

    assert not [m for m in log_messages(caplog) if "Reynolds" in m]


def test_a_finer_grid_of_a_box_is_the_same_fluid_when_the_length_is_stated() -> None:
    """
    A patch is a smaller box on finer cells (40 cells of 0.5 against the box's 32 of 1):

    measured on its own domain it would be another fluid, on the box's length it is the
    box's.
    """
    length = "++case.physics.parameters.reference.length=32.0"
    patch = (
        "case.discretization.spatial.grid=[40,40]",
        "case.discretization.spatial.length=[20.0,20.0]",
    )

    def viscosity(*overrides: str) -> float:
        solver = fresh_solver_for(
            "testing/finite_volume_weakly_compressible_2d", *overrides
        )
        return float(
            finite_volume_solver(solver).physics.require_kinematic_viscosity_lattice()
        )

    box = viscosity()

    assert viscosity(length) == pytest.approx(box, rel=1e-14)
    assert viscosity(length, *patch) == pytest.approx(box, rel=1e-14)
    assert viscosity(*patch) == pytest.approx(box * 20.0 / 32.0, rel=1e-14)


def test_the_reynolds_length_is_a_case_length_whatever_the_units() -> None:
    """A stated ``reference.length`` is in the case's units: in a scaled SI system with
    0.01 m cells it is divided by the cell, so stating the domain's own length (48
    cells, 0.48 m) gives the lattice twin's viscosity and half of it gives half."""
    lattice = float(
        kinetic_solver_of(
            solver_for("testing/minimal_weakly")
        ).physics.require_kinematic_viscosity_lattice()
    )

    def viscosity(length: float) -> float:
        solver = fresh_solver_for(
            "testing/minimal_weakly",
            *UNIT_VARIANTS["SI_scaled"],
            f"++case.physics.parameters.reference.length={length}",
        )
        return float(
            kinetic_solver_of(solver).physics.require_kinematic_viscosity_lattice()
        )

    assert viscosity(0.48) == pytest.approx(lattice, rel=1e-12)
    assert viscosity(0.24) == pytest.approx(lattice / 2.0, rel=1e-12)


def test_mhd_says_a_floored_viscosity_and_a_floored_resistivity_apiece() -> None:
    """One ``viscous time`` row per constant-time population: ``F`` for the viscosity,
    ``Gmag`` for the resistivity, each only when its own time is below the floor, and
    both populations collide at ``tau = 1/2 + eps`` then."""
    inviscid = {"mach": 0.1, "kinematic_viscosity": 1e-30, **MHD_REFERENCE}
    cases = {
        "both": {**inviscid, "magnetic_resistivity": 1e-30},
        "viscosity": {**inviscid, "magnetic_resistivity": 0.05},
        "resistivity": {
            "mach": 0.1,
            "kinematic_viscosity": 0.05,
            "magnetic_resistivity": 1e-30,
            **MHD_REFERENCE,
        },
    }
    expected = {
        "both": {"viscous time", "viscous time (Gmag)"},
        "viscosity": {"viscous time"},
        "resistivity": {"viscous time (Gmag)"},
    }
    floor = 0.5 + 2.0**-52

    for name, parameters in cases.items():
        physics = physics_for(MHD, parameters, grid=(16, 16))
        rows = physics.validation_checks(scale_report())
        scales = lattice_time_scales(physics, observable_fields().observables)

        assert {r.name for r in rows if r.name.startswith("viscous time")} == expected[
            name
        ], name
        assert all(r.status == "WARN" for r in rows if r.name.startswith("viscous"))
        for label, flooring in (
            ("F", "viscous time" in expected[name]),
            ("Gmag", "viscous time (Gmag)" in expected[name]),
        ):
            time_scale = float(scales[label])
            assert (time_scale == floor) == flooring, (name, label)


def test_a_finite_volume_step_says_a_viscosity_below_the_floor_of_its_own_step() -> (
    None
):
    """The finite-volume solver settles no scale report, so the row comes by the rollout
    check, against ``eps dt`` of the step that was taken: a viscous time of ``1e-40`` is
    under the floor of a step of 1e-2 and over that of 1e-30."""
    solver = fresh_solver_for("testing/finite_volume_weakly_compressible_2d")
    solver = finite_volume_solver(solver)
    run_cfg = compose_case("testing/finite_volume_weakly_compressible_2d")
    physics = solver.physics
    assert isinstance(physics, ViscousPhysics)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = initial_fields(run_cfg, solver)
        fields, accepted = invoke_step(solver, fields)
        assert accepted
        quiet = physics.rollout_checks(fields)
        with solver_units(solver):
            patch_parameter(solver.context, ("reynolds",), 1e40)
            driven = physics.rollout_checks(fields)
            fields.observables["dt"] = 1e-30
            tiny_step = physics.rollout_checks(fields)

    assert not [row for row in quiet if row.name == "viscous time"]
    (row,) = [row for row in driven if row.name == "viscous time"]
    assert row.status == "WARN"
    assert row.value is not None and row.value < 1e-30
    assert not [row for row in tiny_step if row.name == "viscous time"]


def hydrostatic_water(viscosity: float, gravity: float, split: str) -> ShallowWater:
    return physics_for(
        ShallowWater,
        {
            "gravity": gravity,
            "Fr": 0.3,
            "reference": {"height": 1.0},
            "kinematic_viscosity": viscosity,
            "pressure_split": split,
        },
        grid=(16, 16),
    )


def test_the_hydrostatic_split_takes_its_viscous_time_over_the_pressure_of_each_cell() -> (
    None
):
    """``t = nu / (g h / 2)`` with the depth ``h`` of the cell, and ``nu / theta_0`` for
    the ``lattice`` split, whatever the depth."""
    depth = torch.tensor([[[[0.5, 1.0], [2.0, 4.0]]]], dtype=torch.float64)
    hydrostatic = hydrostatic_water(0.01, 9.81, "hydrostatic")
    lattice = hydrostatic_water(0.01, 9.81, "lattice")
    step = hydrostatic.lattice_step()

    got = hydrostatic.viscous_time({"height": depth}, **step)
    constant = lattice.viscous_time({"height": depth}, **step)

    torch.testing.assert_close(
        got, 0.01 / (0.5 * 9.81 * depth.to(got)), rtol=1e-12, atol=0
    )
    torch.testing.assert_close(
        constant,
        torch.full_like(constant, 0.01 / lattice.lattice.reference_temperature),
    )


def test_a_hydrostatic_viscosity_is_floored_by_the_time_it_relaxes_by_not_by_theta_0() -> (
    None
):
    """``nu / theta_0`` is above the floor and ``nu / (g h / 2)`` at the reference depth is
    below it: the startup row is for the time the collision reads, which is the second."""
    eps = hydrostatic_water(0.01, 1.0, "lattice").numeric.eps
    viscosity, gravity = 100.0 * eps, 2000.0

    hydrostatic = hydrostatic_water(viscosity, gravity, "hydrostatic")
    lattice = hydrostatic_water(viscosity, gravity, "lattice")

    rows = {row.name for row in hydrostatic.validation_checks(scale_report())}
    assert "viscous time" in rows
    assert "viscous time" not in {
        row.name for row in lattice.validation_checks(scale_report())
    }
