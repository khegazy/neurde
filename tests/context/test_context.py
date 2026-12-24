# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/context/context.py`: what a built context holds, and that every model sees it.

A mistake at initialization is silent: a wrong factor, a missing declaration or a
stale reference converts every number that passes through it. These tests pin the
properties that make such a mistake visible:

- a sealed table is complete and self-consistent, for every physics and solver;
- the context a model holds is the run's own, and a standalone component converts by
  the same table as the embedded one;
- the context moves into the solver's units once, however many brackets ask;
- every name an obstacle publishes is declared.
"""

from __future__ import annotations

import math
from typing import Literal

import pytest
import torch
from neurde import get_model
from neurde.config.common.discretization import resolve_discretization
from neurde.context.identity import Identity
from neurde.fields.variables.spec import VariableSpec, mesoscopic, observable
from neurde.logging import NeurdeProcessLog
from neurde.normalization.normalize import Normalize
from neurde.physics_schemes.base.physics_parameters import BasePhysicsParameters
from neurde.runtime.distributed.process import single_process_config
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base.kinetic_solver import KineticSolver
from neurde.units.dimension import DENSITY, LENGTH, TIME
from neurde.units.quantities import quantity_factor
from neurde.units.table import MissingUnitDeclarationError, UnitDeclarationConflictError
from tests.support.assertions import RTOL, assert_close, narrow
from tests.support.cases import UNIT_VARIANTS, compose_case
from tests.support.contexts import case_context, identity_of
from tests.support.sod_strip import sod_strip
from tests.support.solvers import build_solver, solver_for
from tests.support.units import (
    core_factors,
    factors_of,
    physics_dimensions,
    population_factors,
)

# One case per physics and solver family, and per kind of contributor: obstacles,
# immersed obstacles, moving obstacles, runtime control, a 1-D strip, a mesh. "native"
# leaves the case's own unit system alone.
SWEEP_CASES = [
    ("testing/minimal", "lattice"),
    ("testing/minimal", "SI_scaled"),
    ("testing/minimal_compressible", "SI_scaled"),
    ("testing/minimal_swe", "lattice"),
    ("testing/minimal_mhd", "lattice"),
    ("testing/minimal_weakly", "lattice"),
    ("testing/control_inlet_ramp", "lattice"),
    ("testing/control_forcing_ramp", "lattice"),
    ("sod/subsonic", "SI_scaled"),
    ("lodi/thermal_step", "lattice"),
    ("flow_around_objects/cylinder", "lattice"),
    ("ibm/cylinder_stationary", "lattice"),
    ("motion/cylinder_radius_ramp", "native"),
    ("motion/cylinder_radius_ramp", "lattice"),
    ("acoustic/long_quadrupole", "SI"),
    ("testing/finite_volume_raw_sod", "lattice"),
    ("sod/default", "native"),
]
SWEEP = [
    pytest.param(
        case,
        () if variant == "native" else UNIT_VARIANTS[variant],
        id=f"{case}-{variant}",
    )
    for case, variant in SWEEP_CASES
]
LATTICE_SWEEP = [
    pytest.param(case, UNIT_VARIANTS[variant], id=f"{case}-{variant}")
    for case, variant in SWEEP_CASES
    if variant == "lattice"
]

CASE = "testing/minimal_compressible"


def _tensor_parameters(
    parameters: BasePhysicsParameters,
) -> dict[str, torch.Tensor]:
    """The stated parameters that are tensors, by name."""
    return {
        name: value
        for name in parameters.field_names()
        if isinstance(value := parameters.by_name(name), torch.Tensor)
    }


def _normalize_models(built: torch.nn.Module) -> list[Normalize]:
    """The models a standalone build holds that carry a context."""
    if isinstance(built, Normalize):
        return [built]
    return [m for m in built.children() if isinstance(m, Normalize)]


# ------------------------------------------------------------------------------------ #
#                           What a built context holds                                 #
# ------------------------------------------------------------------------------------ #


def test_the_context_takes_no_member_it_was_not_built_with() -> None:
    """Its grid and parameters move with a bracket; nothing can be added beside them."""
    ctx = case_context(compose_case("testing/minimal"))
    with pytest.raises(AttributeError):
        setattr(ctx, "lattice_parameters", ctx.physics_parameters)


def test_a_built_context_holds_its_physics_s_quantities() -> None:
    """The parameters convert by the physics' quantities, so the table has them from
    the build: before any model binds."""
    ctx = case_context(compose_case(CASE, UNIT_VARIANTS["SI_scaled"]))
    assert ctx.units.get("R_specific") and ctx.units.get("F")
    assert not ctx.variables.sealed


@pytest.mark.parametrize("case", ["testing/minimal", CASE])
def test_a_context_moves_to_solver_units_once(case: str) -> None:
    """A model nested in another's bracket finds the context already moved."""
    ctx = case_context(compose_case(case, UNIT_VARIANTS["SI_scaled"]))
    assert ctx.to_solver_units()
    lattice_grid = ctx.grid
    lattice_parameters = ctx.physics_parameters
    assert not ctx.to_solver_units()
    assert ctx.grid is lattice_grid
    assert ctx.physics_parameters is lattice_parameters
    ctx.to_case_units()
    assert not ctx.in_solver_units


def test_in_solver_units_each_parameter_is_divided_by_its_factor() -> None:
    """Each stated field converts by the factor of its own name."""
    ctx = case_context(compose_case(CASE, UNIT_VARIANTS["SI_scaled"]))
    authored = _tensor_parameters(ctx.physics_parameters)
    ctx.to_solver_units()
    lattice = ctx.physics_parameters
    converted = 0
    for name, value in authored.items():
        entry = ctx.units.get(name)
        factor = 1.0 if entry is None or entry.factor is None else entry.factor
        torch.testing.assert_close(
            lattice.by_name(name), value / factor, rtol=RTOL, atol=0.0
        )
        converted += factor != 1.0
    assert converted > 0


# ------------------------------------------------------------------------------------ #
#                           A sealed table is complete                                 #
# ------------------------------------------------------------------------------------ #


def test_the_context_declares_into_its_variables_and_its_units_and_seals_both() -> None:
    """`declare` puts a model's variables in `variables` and its quantities in `units`;
    `seal` closes both, and a variable marked for conversion with no dimension
    refuses."""
    ctx = case_context(compose_case("testing/minimal"))
    ctx.declare((mesoscopic("probe_flux", owner="probe"),))
    assert ctx.units["probe_flux"].label == "-"
    assert not ctx.units.sealed and not ctx.variables.sealed

    ctx.seal()
    assert ctx.units.sealed and ctx.variables.sealed
    assert "probe_flux" in ctx.variables.catalog.names()

    unitless = case_context(compose_case("testing/minimal"))
    unitless.declare((VariableSpec("phi", "mesoscopic", "convert", owner="x"),))
    with pytest.raises(MissingUnitDeclarationError, match="phi"):
        unitless.seal()
    assert not unitless.units.sealed


def test_a_spec_states_the_dimension_that_the_units_take() -> None:
    """A spec with a dimension declares it, so the units hold it with no second table;
    a spec with none leaves the name to the core table; two dimensions for one name
    refuse."""
    ctx = case_context(compose_case("testing/minimal"))
    ctx.declare((observable("probe_length", 2, owner="probe", dimension=LENGTH),))
    assert ctx.units["probe_length"].dimension == LENGTH
    assert ctx.units["probe_length"].factor is not None

    ctx.declare((observable("density", 2, owner="probe"),))
    assert ctx.units["density"].dimension == DENSITY

    with pytest.raises(UnitDeclarationConflictError, match="probe_length"):
        ctx.declare((observable("probe_length", 2, owner="other", dimension=TIME),))


@pytest.mark.parametrize(("case", "overrides"), SWEEP)
def test_a_sealed_table_gives_every_convertible_variable_a_factor(
    case: str, overrides: tuple[str, ...]
) -> None:
    context = solver_for(case, *overrides).context
    table = context.units
    assert table.sealed and context.variables.sealed
    for spec in context.variables.catalog.convertible():
        assert table[spec.name].factor is not None, f"{spec.name} has no factor"


@pytest.mark.parametrize(("case", "overrides"), SWEEP)
def test_every_entry_and_scale_of_a_sealed_table_is_finite(
    case: str, overrides: tuple[str, ...]
) -> None:
    """A dimension and a factor go together; a factor is positive, an offset finite."""
    context = solver_for(case, *overrides).context
    for name, entry in context.units.items():
        assert (entry.dimension is None) == (entry.factor is None), (name, entry)
        if entry.factor is not None:
            assert math.isfinite(entry.factor) and entry.factor > 0, (name, entry)
        assert math.isfinite(entry.offset), (name, entry)
    for name, scale in context.units.conversion.characteristic_scales.items():
        assert math.isfinite(scale) and scale > 0, (name, scale)


@pytest.mark.parametrize(("case", "overrides"), SWEEP)
def test_the_table_is_built_for_the_physics_dimension(
    case: str, overrides: tuple[str, ...]
) -> None:
    ctx = solver_for(case, *overrides).context
    assert 1 <= ctx.grid.physical_dimension <= ctx.grid.D
    assert ctx.units.conversion.dim == ctx.grid.physical_dimension


@pytest.mark.parametrize(("case", "overrides"), SWEEP)
def test_the_context_is_named_by_its_run(case: str, overrides: tuple[str, ...]) -> None:
    run_cfg = compose_case(case, overrides)
    assert (
        identity_of(solver_for(case, *overrides).context).key
        == Identity.from_run(run_cfg).key
    )


@pytest.mark.parametrize(("case", "overrides"), SWEEP)
def test_every_model_of_a_solver_is_bound_to_the_solvers_context(
    case: str, overrides: tuple[str, ...]
) -> None:
    solver = solver_for(case, *overrides)
    models = [m for m in solver.modules() if isinstance(m, Normalize)]
    assert models
    assert all(m.context is solver.context for m in models)


@pytest.mark.parametrize(("case", "overrides"), SWEEP)
def test_a_kinetic_solver_runs_on_the_contexts_numerics_and_parameters(
    case: str, overrides: tuple[str, ...]
) -> None:
    """The solver's live parameters are the context's own, so the two cannot drift."""
    solver = solver_for(case, *overrides)
    solver = kinetic_solver_of(solver)
    ctx = solver.context
    if isinstance(solver, KineticSolver):
        assert solver.physics.lattice is solver.lattice
        assert solver.lattice.numeric == ctx.numeric
        assert solver.physics.physics_parameters is ctx.physics_parameters
    live = solver.physics.physics_parameters
    for name in live.own_names():
        assert ctx.physics_parameters.by_name(name) == pytest.approx(
            live.by_name(name)
        ), name


@pytest.mark.parametrize(("case", "overrides"), LATTICE_SWEEP)
def test_a_lattice_table_converts_nothing(
    case: str, overrides: tuple[str, ...]
) -> None:
    """The fixed point: lattice numbers are the case's numbers."""
    ctx = solver_for(case, *overrides).context
    assert all(entry.factor in (None, 1.0) for _, entry in ctx.units.items())
    lattice = ctx.physics_parameters.converted(ctx.units)
    for name, value in _tensor_parameters(ctx.physics_parameters).items():
        assert torch.equal(narrow(lattice.by_name(name), torch.Tensor), value), name


# ------------------------------------------------------------------------------------ #
#                       One fact asked two ways, one answer                            #
# ------------------------------------------------------------------------------------ #


@pytest.mark.parametrize("model_type", ["learned_closure", "collision"])
def test_a_standalone_component_is_bound_to_a_context(
    model_type: Literal["learned_closure", "collision"],
) -> None:
    """`get_model` binds a component trained alone, as a rollout would."""
    run_cfg = compose_case(CASE)
    built = get_model(
        model_type,
        run_cfg,
        process_config=single_process_config(device="cpu"),
        logger=NeurdeProcessLog.null(f"tests.standalone.{model_type}"),
        discretization=resolve_discretization(run_cfg.simulation.discretization),
    )
    models = _normalize_models(built)
    assert models
    for model in models:
        assert model.context is not None, type(model).__name__
        assert model.context.units.system.name == (run_cfg.simulation.units or "none")


@pytest.mark.parametrize(
    ("case", "overrides", "model_type"),
    [
        pytest.param(
            "acoustic/long_quadrupole", UNIT_VARIANTS["SI"], "learned_closure", id="SI"
        ),
        pytest.param(CASE, (), "learned_closure", id="compressible-learned-closure"),
        pytest.param(CASE, (), "collision", id="compressible-collision"),
    ],
)
def test_a_standalone_component_converts_by_the_embedded_table(
    case: str,
    overrides: tuple[str, ...],
    model_type: Literal["learned_closure", "collision"],
) -> None:
    """
    A closure trained alone and the same closure inside a solver convert by the same
    table: every factor, label and offset they share, the scales, the parameters and
    their lattice-frame values.
    """
    run_cfg = compose_case(case, overrides)
    embedded = solver_for(case, *overrides).context
    built = get_model(
        model_type,
        run_cfg,
        process_config=single_process_config(device="cpu"),
        discretization=resolve_discretization(run_cfg.simulation.discretization),
        logger=NeurdeProcessLog.null(f"tests.standalone.{model_type}"),
    )
    alone = _normalize_models(built)[0].context
    assert alone.variables.sealed
    assert alone.units.system.name == embedded.units.system.name
    alone_entries, embedded_entries = (
        dict(alone.units.items()),
        dict(embedded.units.items()),
    )
    shared = alone_entries.keys() & embedded_entries.keys()
    assert {"density", "pressure", "velocity"} <= shared
    for name in shared:
        assert alone_entries[name] == embedded_entries[name], name
    assert_close(
        alone.units.conversion.characteristic_scales,
        embedded.units.conversion.characteristic_scales,
    )
    embedded_lattice = embedded.physics_parameters.converted(embedded.units)
    alone_lattice = alone.physics_parameters.converted(alone.units)
    for name, value in _tensor_parameters(embedded_lattice).items():
        torch.testing.assert_close(
            alone_lattice.by_name(name), value, rtol=RTOL, atol=0.0
        )


# ------------------------------------------------------------------------------------ #
#                     Every name written is declared, once                             #
# ------------------------------------------------------------------------------------ #


@pytest.mark.parametrize(
    ("case", "overrides"),
    [
        ("motion/cylinder_radius_ramp", ()),
        ("ibm/cylinder_stationary", UNIT_VARIANTS["lattice"]),
    ],
)
def test_every_name_an_obstacle_publishes_is_declared(
    case: str, overrides: tuple[str, ...]
) -> None:
    """
    The managers declare their obstacles' outputs by id when they bind, and publish
    them on the carrier by id when a rollout starts: the two must be the same names.
    """
    solver = build_solver(compose_case(case, overrides))[0]
    solver = kinetic_solver_of(solver)
    fields = solver.make_fields()
    published = 0
    if solver.obstacles.walls is not None:
        solver.obstacles.walls.publish(fields)
        published += 1
    if solver.obstacles.immersed is not None:
        solver.obstacles.immersed.publish_markers(fields)
        published += 1
    assert published
    declared = {name for _, name in solver.context.variables.catalog.specs}
    assert set(fields.obstacles)
    assert set(fields.obstacles) <= declared


def test_a_solvers_factor_table_is_exactly_central_plus_its_own_physics() -> None:
    """
    A solver knows the shared vocabulary and its OWN physics' names -- no more.

    Not the union over all physics: a compressible solver must not carry acoustic's
    ``q`` or shallow water's ``height``. That is what makes an undeclared name fail
    loudly rather than resolving through some other physics' entry. Plus its own
    populations: those are DERIVED, not declared -- each takes the factor of the quantity
    its moment reconstructs, so they are the physics' declared moments fanned
    out over the family.
    """
    solver = sod_strip(density=2.0, unit_system="SI")
    conversion = solver.context.units.conversion
    dim = conversion.dim
    physics_cls = type(kinetic_solver_of(solver).physics)
    expected = core_factors(conversion.characteristic_scales, dim)
    expected.update(
        {
            name: quantity_factor(dimension, conversion, dim)
            for name, dimension in physics_dimensions(physics_cls, dim).items()
            if dimension is not None
        }
    )
    expected.update(population_factors(physics_cls, expected, dim))

    factors = factors_of(solver.context.units)

    assert factors == expected, (
        f"extra: {sorted(set(factors) - set(expected))}, "
        f"missing: {sorted(set(expected) - set(factors))}"
    )
    for foreign in ("q", "F_src", "height", "gravity", "magnetic_field"):
        assert foreign not in factors, f"belongs to another physics: {foreign!r}"


def test_parameters_are_read_as_the_physics_s_own_class() -> None:
    """A reader that needs a physics' names asks for its class; another physics is an
    error that names the reader."""
    from neurde.physics_schemes.compressible_fluids.parameters import (
        CompressibleFluidsPhysicsParameters,
    )

    compressible = case_context(compose_case("testing/minimal_compressible"))
    parameters = compressible.physics_parameters_as(
        CompressibleFluidsPhysicsParameters, reader="a test"
    )
    assert parameters is compressible.physics_parameters

    weakly = case_context(compose_case("testing/minimal_weakly"))
    with pytest.raises(TypeError, match="a test needs CompressibleFluidsPhys"):
        weakly.physics_parameters_as(
            CompressibleFluidsPhysicsParameters, reader="a test"
        )


def test_parameters_can_be_read_in_the_case_s_units_from_inside_the_solver_s() -> None:
    from neurde.physics_schemes.compressible_fluids.parameters import (
        CompressibleFluidsPhysicsParameters,
    )

    ctx = case_context(compose_case(CASE, UNIT_VARIANTS["SI_scaled"]))
    authored = ctx.physics_parameters_as(
        CompressibleFluidsPhysicsParameters, reader="a test"
    ).R_specific
    ctx.to_solver_units()
    try:
        in_solver = ctx.physics_parameters_as(
            CompressibleFluidsPhysicsParameters, reader="a test"
        ).R_specific
        in_case = ctx.physics_parameters_as(
            CompressibleFluidsPhysicsParameters, reader="a test", case_units=True
        ).R_specific
    finally:
        ctx.to_case_units()

    assert not torch.isclose(in_solver, authored)
    assert_close(in_case, authored)


@pytest.mark.parametrize("case", ["sod/default", "testing/minimal_compressible"])
def test_a_context_names_its_physics_observables_in_the_runs_dimension(
    case: str,
) -> None:
    """The one accessor a run reads (the momentum carrier first), whichever model
    asks."""
    ctx = case_context(compose_case(case))

    assert ctx.core_observables == ctx.physics_cls.core_observables(ctx.grid.D)
    assert ctx.core_observables[0] == "density"


def test_a_context_names_the_unit_of_a_variable_it_declares_and_none_for_any_other() -> (
    None
):
    from tests.support.cases import compose_case
    from tests.support.contexts import case_context

    context = case_context(compose_case("sod/subsonic"))

    assert context.unit_label("density") == context.units["density"].label
    assert context.unit_label("not_a_variable") is None
