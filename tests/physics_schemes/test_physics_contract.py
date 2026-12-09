# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What every registered physics presents, held by the registry rather than by convention.

A physics differs from another where its physics does. Where it does not, an
initializer, a forcing law or a recorder reads the same name from any of them; these
tests pin those names, so a sixth physics meets them too.
"""

from __future__ import annotations

import neurde.physics_schemes.plugins  # noqa: F401  (populates PHYSICS_REGISTRY)
import pytest
import torch
from neurde.fields.variables.names import viscous_time_key
from neurde.initialization.context import InitializeContext
from neurde.normalization.units_norm import conversion_factor
from neurde.physics_schemes.acoustic.parameters import AcousticPhysicsParameters
from neurde.physics_schemes.base.physics_parameters import (
    BasePhysicsParameters,
    IsothermalPhysicsParameters,
)
from neurde.physics_schemes.common.capabilities import (
    ConstantTemperature,
    StatedByPressure,
)
from neurde.physics_schemes.common.isothermal import IsothermalPhysics
from neurde.physics_schemes.compressible_fluids.parameters import (
    CompressibleFluidsPhysicsParameters,
)
from neurde.physics_schemes.registry import PHYSICS_REGISTRY
from neurde.physics_schemes.shallow_water.parameters import (
    ShallowWaterPhysicsParameters,
)
from neurde.simulation.access import kinetic_solver_of
from pydantic import ValidationError
from tests.support.cases import compose_case, load_case_initialize
from tests.support.contexts import patch_parameter
from tests.support.fields import initial_fields
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.relaxation import lattice_time_scales
from tests.support.solvers import (
    build_solver,
    fresh_solver_for,
    rollout_from_case_initialize,
    solver_default_dtype,
    solver_for,
    solver_units,
)

CASE_OF = {
    "acoustic": "testing/minimal",
    "compressible_fluids": "testing/minimal_compressible",
    "compressible_mhd": "testing/minimal_compressible_mhd",
    "mhd": "testing/minimal_mhd",
    "shallow_water": "testing/minimal_swe",
    "weakly_compressible_isothermal_fluids": "testing/minimal_weakly",
}
"""A small case of each physics."""

HAS_KINEMATIC_VISCOSITY = {
    "acoustic": True,
    "compressible_fluids": False,
    "compressible_mhd": False,
    "mhd": True,
    "shallow_water": True,
    "weakly_compressible_isothermal_fluids": True,
}
"""The compressible case authors a dynamic viscosity, which relaxes by the tau
relation."""

ISOTHERMAL = ["mhd", "weakly_compressible_isothermal_fluids"]
CONSTANT_TEMPERATURE = [*ISOTHERMAL, "shallow_water"]


def test_every_physics_has_a_case_here() -> None:
    assert set(CASE_OF) == set(PHYSICS_REGISTRY) == set(HAS_KINEMATIC_VISCOSITY)


@pytest.mark.parametrize("physics_type", sorted(CASE_OF))
def test_a_step_records_every_core_observable_and_the_viscous_time_of_each_population(
    physics_type: str,
) -> None:
    run_cfg = compose_case(CASE_OF[physics_type])
    solver, discretization = build_solver(run_cfg)
    physics = kinetic_solver_of(solver).physics
    assert physics is not None

    _, recorded = rollout_from_case_initialize(solver, run_cfg, discretization, steps=1)

    assert set(physics.context.core_observables) <= set(recorded)
    for label in physics.populations.labels:
        assert bool((recorded[viscous_time_key(label)] > 0.0).all()), label


@pytest.mark.parametrize("physics_type", sorted(CASE_OF))
def test_a_step_records_the_viscous_time_the_physics_states_for_each_population(
    physics_type: str,
) -> None:
    """``viscous_time_<label>`` is ``viscous_times`` of the state the step began from,
    in lattice steps: the viscous time itself, not the ``1/2 + t`` of the collision."""
    run_cfg = compose_case(CASE_OF[physics_type])
    solver, discretization = build_solver(run_cfg)
    solver = kinetic_solver_of(solver)
    physics = solver.physics
    assert physics is not None
    with solver_default_dtype(solver):
        initial = load_case_initialize(run_cfg)(
            solver, InitializeContext.from_run(run_cfg)
        )
    with solver_units(solver):
        times = physics.viscous_times(
            initial.fields.observables, **physics.lattice_step()
        )

    _, recorded = rollout_from_case_initialize(solver, run_cfg, discretization, steps=1)

    for label, stated in times.items():
        got = recorded[viscous_time_key(label)].flatten()[0]
        torch.testing.assert_close(
            got, stated.flatten()[0], rtol=1e-9, atol=1e-13, msg=label
        )


@pytest.mark.parametrize("physics_type", sorted(CASE_OF))
def test_the_lattice_step_relaxes_each_population_by_the_time_the_physics_states(
    physics_type: str,
) -> None:
    """``relaxations`` is ``viscous_times`` at the lattice's step: one collision per
    declared population, in order, at ``tau = 1/2 + t`` of the one statement of the
    physics, and only the mass population takes the stabilizer's scale."""
    run_cfg = compose_case(CASE_OF[physics_type])
    solver = fresh_solver_for(CASE_OF[physics_type])
    solver = kinetic_solver_of(solver)
    physics = solver.physics
    assert physics is not None
    with solver_default_dtype(solver):
        initial = load_case_initialize(run_cfg)(
            solver, InitializeContext.from_run(run_cfg)
        )
    with solver_units(solver):
        step = physics.lattice_step()
        times = physics.viscous_times(initial.fields.observables, **step)
        scales = lattice_time_scales(physics, initial.fields.observables)
        tau = physics.get_collision_time_scale(**initial.fields.observables)
    labels = physics.populations.labels
    mass = physics.populations.mass_label

    assert float(step["dt"]) == 1.0
    assert float(step["node_variance"]) == physics.lattice.reference_temperature
    assert set(times) == set(labels)
    assert list(scales) == list(labels)
    for label, scale in scales.items():
        torch.testing.assert_close(scale, 0.5 + times[label], rtol=0.0, atol=0.0)
    torch.testing.assert_close(tau, 0.5 + times[mass], rtol=0.0, atol=0.0)
    assert bool((tau > 0.5).all()), "BGK needs tau > 1/2"


@pytest.mark.parametrize("physics_type", sorted(CASE_OF))
def test_the_lattice_viscosity_is_declared_on_every_physics(physics_type: str) -> None:
    """Readable on any physics; ``None`` where the case authors no kinematic
    viscosity."""
    physics = kinetic_solver_of(solver_for(CASE_OF[physics_type])).physics
    assert physics is not None

    viscosity = physics.kinematic_viscosity_lattice

    assert (viscosity is not None) == HAS_KINEMATIC_VISCOSITY[physics_type]
    if viscosity is not None:
        assert float(viscosity) > 0.0


@pytest.mark.parametrize("physics_type", sorted(CASE_OF))
def test_the_convection_selector_is_authored_the_same_way_on_every_physics(
    physics_type: str,
) -> None:
    physics = solver_for(
        CASE_OF[physics_type], "++case.physics.parameters.convection_velocity=0.25"
    ).physics
    assert physics is not None

    assert physics.policies.convection_velocity == 0.25


@pytest.mark.parametrize("physics_type", CONSTANT_TEMPERATURE)
def test_a_constant_temperature_physics_paints_its_one_temperature_per_sample(
    physics_type: str,
) -> None:
    physics = kinetic_solver_of(solver_for(CASE_OF[physics_type])).physics
    assert isinstance(physics, ConstantTemperature)
    like = torch.zeros(3, 2, 4, 5, dtype=physics.numeric.dtype)

    temperature = physics.constant_temperature(like)

    assert temperature.shape == (3, 1, 1, 1)
    torch.testing.assert_close(
        temperature, physics.physics_parameters.temperature.expand(3, 1, 1, 1)
    )


@pytest.mark.parametrize("physics_type", sorted(CASE_OF))
def test_only_the_physics_with_a_sound_speed_pin_are_isothermal_physics(
    physics_type: str,
) -> None:
    """Shallow water pins its temperature but has a celerity, not a sound speed."""
    physics = kinetic_solver_of(solver_for(CASE_OF[physics_type])).physics

    assert isinstance(physics, IsothermalPhysics) == (physics_type in ISOTHERMAL)


def _default_convection_speed(
    physics_type: str,
) -> tuple[float | None, BasePhysicsParameters]:
    """The fallback convection speed of the case of *physics_type*, as the solver asks."""
    physics = kinetic_solver_of(solver_for(CASE_OF[physics_type])).physics
    assert physics is not None
    parameters = physics.context.physics_parameters.case
    temperature = physics.lattice.reference_temperature * conversion_factor(
        physics.context.units, "temperature"
    )
    return parameters.default_convection_velocity(
        lattice_temperature=temperature
    ), parameters


@pytest.mark.parametrize("physics_type", ["acoustic", *ISOTHERMAL])
def test_an_isothermal_physics_defaults_the_convection_speed_to_its_sound_speed(
    physics_type: str,
) -> None:
    speed, parameters = _default_convection_speed(physics_type)

    # The case is in lattice units, where the conversion is the identity.
    assert isinstance(
        parameters, AcousticPhysicsParameters | IsothermalPhysicsParameters
    )
    assert speed == pytest.approx(float(parameters.fluid_sound_speed), rel=1e-12)


def test_shallow_water_defaults_the_convection_speed_to_its_celerity() -> None:
    speed, parameters = _default_convection_speed("shallow_water")

    assert isinstance(parameters, ShallowWaterPhysicsParameters)
    assert speed == pytest.approx(float(parameters.celerity), rel=1e-12)


def test_compressible_fluids_default_the_convection_speed_to_the_sound_speed_of_the_lattice() -> (
    None
):
    speed, parameters = _default_convection_speed("compressible_fluids")

    assert isinstance(parameters, CompressibleFluidsPhysicsParameters)
    physics = kinetic_solver_of(solver_for(CASE_OF["compressible_fluids"])).physics
    assert physics is not None
    temperature = physics.lattice.reference_temperature * conversion_factor(
        physics.context.units, "temperature"
    )
    assert speed == pytest.approx(
        (
            float(parameters.specific_heat_ratio)
            * float(parameters.R_specific)
            * temperature
        )
        ** 0.5,
        rel=1e-12,
    )


def test_a_physics_with_no_reference_wave_speed_opts_out_of_the_convective_time() -> (
    None
):
    speed, _ = _default_convection_speed("compressible_mhd")

    assert speed is None


@pytest.mark.parametrize("physics_type", sorted(CASE_OF))
def test_a_physics_is_required_as_its_own_class_and_no_other(physics_type: str) -> None:
    physics = kinetic_solver_of(solver_for(CASE_OF[physics_type])).physics
    own_class = PHYSICS_REGISTRY[physics_type]
    other = next(cls for name, cls in PHYSICS_REGISTRY.items() if name != physics_type)

    assert own_class.require(physics, reader="the test") is physics
    with pytest.raises(TypeError, match=f"the test requires a {other.__name__}"):
        other.require(physics, reader="the test")
    with pytest.raises(TypeError, match="requires a"):
        own_class.require(None, reader="the test")


def test_only_physics_that_take_a_p_ref_say_where_to_author_it() -> None:
    """The fluctuation-referenced physics take an ambient; the rest have none to
    name."""
    hints = {
        name: cls.absent_pressure_reference_hint
        for name, cls in PHYSICS_REGISTRY.items()
    }

    assert "p_ref" in hints.pop("weakly_compressible_isothermal_fluids")
    assert "p_ref" in hints.pop("acoustic")
    assert all("p_ref" not in hint for hint in hints.values())


PRESSURE_PHYSICS = ["compressible_fluids", "weakly_compressible_isothermal_fluids"]
"""The physics that record a pressure (`get_pressure`); MHD has the ideal-gas
`get_density` but records none, and acoustic and shallow water have
neither."""


@pytest.mark.parametrize("physics_type", PRESSURE_PHYSICS)
def test_get_density_inverts_the_pressure_the_physics_records(
    physics_type: str,
) -> None:
    """A boundary prescribes a pressure in the units the physics records it in, so the
    density it asks for is the one whose recorded pressure that is."""
    physics = kinetic_solver_of(solver_for(CASE_OF[physics_type])).physics
    assert isinstance(physics, StatedByPressure)
    density = torch.tensor([0.9, 1.0, 1.3], dtype=torch.float64)
    temperature = torch.full_like(density, 0.3)

    pressure = physics.get_pressure({"density": density, "temperature": temperature})

    torch.testing.assert_close(
        physics.get_density(pressure, temperature),
        density,
        rtol=1e-12,
        atol=0.0,
    )


AUTHORED_VISCOSITY = {
    "acoustic": [("kinematic_viscosity",)],
    "compressible_fluids": [("dynamic_viscosity",)],
    "mhd": [
        ("reynolds",),
        ("prandtl_m",),
        ("~reynolds", "kinematic_viscosity"),
        ("~prandtl_m", "magnetic_resistivity"),
    ],
    "shallow_water": [("reynolds",), ("~reynolds", "kinematic_viscosity")],
    "weakly_compressible_isothermal_fluids": [("reynolds",)],
}
"""Each way a physics authors a viscosity or a diffusivity: the field to set, led by the
field a case states instead when it must give way. ``compressible_mhd`` states
dissipation by an excess or by these and has its own refusal tests
(`tests/physics_schemes/compressible_mhd/test_dissipation.py`)."""


def authored_viscosity(
    physics_type: str, field: tuple[str, ...], value: float
) -> list[str]:
    """The overrides that author *value* as the viscosity of a case of
    *physics_type*."""
    prefix = "case.physics.parameters"
    if len(field) == 1:
        return [f"{prefix}.{field[0]}={value!r}"]
    removed, name = field
    return [f"~{prefix}.{removed[1:]}", f"+{prefix}.{name}={value!r}"]


AUTHORED_ROWS = [
    pytest.param(physics, field, id=f"{physics}-{'-'.join(field)}")
    for physics, fields in AUTHORED_VISCOSITY.items()
    for field in fields
]


@pytest.mark.parametrize(("physics_type", "field"), AUTHORED_ROWS)
@pytest.mark.parametrize("value", [0.0, -1.0])
def test_an_authored_viscosity_at_or_below_zero_is_refused_at_compose(
    physics_type: str, field: tuple[str, ...], value: float
) -> None:
    """A viscosity that is not positive has no collision time above the validity bound:
    it is refused where the case is authored, not clamped in a step that was asked to
    run inviscid."""
    with pytest.raises(ValidationError, match="greater than 0|must be positive"):
        compose_case(
            CASE_OF[physics_type], authored_viscosity(physics_type, field, value)
        )


@pytest.mark.parametrize(("physics_type", "field"), AUTHORED_ROWS)
def test_a_tiny_positive_authored_viscosity_is_legal(
    physics_type: str, field: tuple[str, ...]
) -> None:
    """The refusal is of what is not a viscosity; a positive one however small composes
    and is floored where it is read."""
    run_cfg = compose_case(
        CASE_OF[physics_type], authored_viscosity(physics_type, field, 1e-30)
    )

    assert run_cfg.case.physics.type == physics_type


VISCOUS_LEAVES = {
    "acoustic": ("kinematic_viscosity",),
    "compressible_fluids": ("dynamic_viscosity",),
    "compressible_mhd": ("relaxation_excess", "magnetic_relaxation_excess"),
    "mhd": ("viscosity_quantity",),
    "shallow_water": ("kinematic_viscosity",),
    "weakly_compressible_isothermal_fluids": ("reynolds",),
}
"""The physics-parameter leaves that set the relaxation times of each physics, which a
test sets negative (MHD's resistivity follows its viscosity through the magnetic Prandtl
number, so both populations go with the one leaf)."""


@pytest.mark.parametrize("physics_type", sorted(CASE_OF))
def test_a_negative_viscosity_collides_at_the_lattice_floor(
    physics_type: str,
) -> None:
    """Whatever puts a viscous time below zero, no population is collided below ``tau =
    1/2 + eps``: the floor is where the lattice reads the time, not in a physics."""
    run_cfg = compose_case(CASE_OF[physics_type])
    solver = fresh_solver_for(CASE_OF[physics_type])
    solver = kinetic_solver_of(solver)
    physics = solver.physics
    assert physics is not None
    with solver_default_dtype(solver):
        initial = load_case_initialize(run_cfg)(
            solver, InitializeContext.from_run(run_cfg)
        )
    with solver_units(solver):
        before = lattice_time_scales(physics, initial.fields.observables)
        for leaf in VISCOUS_LEAVES[physics_type]:
            patch_parameter(solver.context, (leaf,), -0.5)
        after = lattice_time_scales(physics, initial.fields.observables)
        tau = physics.get_collision_time_scale(**initial.fields.observables)
    floor = 0.5 + physics.numeric.eps

    assert list(after) == list(physics.populations.labels)
    for label, scale in before.items():
        assert float(scale.min()) > floor + 1e-6, label
    for label, scale in after.items():
        assert bool((scale == floor).all()), label
    assert bool((tau == floor).all())


FINITE_VOLUME_PARTS = {
    "compressible_fluids": "testing/finite_volume_raw_sod",
    "compressible_mhd": "testing/minimal_compressible_mhd_finite_volume",
    "shallow_water": "shallow_water/finite_volume_wave",
    "weakly_compressible_isothermal_fluids": "testing/finite_volume_weakly_compressible_2d",
}
"""A case of each physics the finite-volume solver runs."""

STEP = 1e-2


@pytest.mark.parametrize("physics_type", sorted(FINITE_VOLUME_PARTS))
def test_a_negative_viscosity_relaxes_the_finite_volume_step_at_eps_dt(
    physics_type: str,
) -> None:
    """The finite-volume collision reads the same relation at its own step: no population
    relaxes by a time below ``eps dt``, from any negative viscosity."""
    run_cfg = compose_case(FINITE_VOLUME_PARTS[physics_type])
    solver = fresh_solver_for(FINITE_VOLUME_PARTS[physics_type])
    solver = finite_volume_solver(solver)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = initial_fields(run_cfg, solver)
        with solver_units(solver):
            collision = solver.collision
            collision.viscous_time(fields, STEP)
            before = collision.population_taus(fields, STEP)
            for leaf in VISCOUS_LEAVES[physics_type]:
                patch_parameter(solver.context, (leaf,), -0.5)
            collision.viscous_time(fields, STEP)
            after = collision.population_taus(fields, STEP)
    floor = solver.numeric.eps * STEP

    assert set(after) == set(solver.physics.populations.labels)
    for label, tau in before.items():
        assert float(tau.min()) > 1e3 * floor, label
    for label, tau in after.items():
        assert bool((tau == floor).all()), label


@pytest.mark.parametrize("physics_type", sorted(FINITE_VOLUME_PARTS))
def test_the_populations_a_physics_lists_as_own_time_are_the_ones_with_a_time_of_their_own(
    physics_type: str,
) -> None:
    """
    ``own_time`` is what keeps the closures off a population and gives it the time the
    physics states for it.

    It agrees with ``viscous_times``: a population is listed
    exactly when its time is not the tensor of the mass population.
    """
    run_cfg = compose_case(FINITE_VOLUME_PARTS[physics_type])
    solver = finite_volume_solver(fresh_solver_for(FINITE_VOLUME_PARTS[physics_type]))
    with torch.no_grad(), solver_default_dtype(solver):
        fields = initial_fields(run_cfg, solver)
        with solver_units(solver):
            physics = solver.physics
            times = physics.viscous_times(
                fields.observables, **solver.collision.time_arguments(fields, STEP)
            )
    mass = times[physics.populations.mass_label]

    assert {label for label, time in times.items() if time is not mass} == set(
        physics.own_time
    )
