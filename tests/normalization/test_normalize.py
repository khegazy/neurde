# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/normalization/normalize.py`: the model that converts what it is given and undoes
its own work.

Two rules `Normalize` exists to guarantee: a model undoes its own work and nobody else's,
and it applies only the difference between what it is given and what it wants. Together
they let several models with different targets run inside one step without interfering
-- which the shell's mixins could not express, because they decided what to convert from
state spread across the model and could not say afterwards what they had done.

Covered here: the model on a carrier (what is applied, what is restored, what a refused
carrier leaves behind), binding a context and declaring a model's units into it, the
bracket that `advance` opens around a rollout (the grid and the parameters move in and come
back, only the outermost bracket moves them), what a model may leave behind after a real
step, and the frame transform stressed through whole rollouts: repeated forwards, a
forward that dies, seeding from case-unit observables, acoustic source amplitudes.
"""

from __future__ import annotations

import pytest
import torch
from neurde.fields import Fields
from neurde.forcing.laws.multipole import MultipoleSourcesLaw
from neurde.initialization.loader import run_initialize
from neurde.normalization import SOLVER_UNITS, Normalize
from neurde.normalization.normalize import UntaggedPartitionError
from neurde.physics_schemes.compressible_fluids.parameters import (
    CompressibleFluidsPhysicsParameters,
)
from neurde.simulation.access import kinetic_solver_of
from neurde.simulation.rollout_results import forecast_on
from neurde.units.dimension import UnitDimension
from tests.support.assertions import narrow, present
from tests.support.cases import (
    CASE_ACOUSTIC_MONOPOLE,
    MINIMAL_LBM_CASES,
    SI_DENSITY,
    UNIT_VARIANTS,
    apply_periodic_box,
    apply_si_gauge,
    compose_case,
    multipole_sources,
)
from tests.support.contexts import (
    case_context,
    grid_context,
    patch_parameter,
    tensor_leaves,
)
from tests.support.sod_strip import sod_strip, sod_strip_fields, sod_strip_observables
from tests.support.solvers import build_solver, rollout_from_case_initialize


class Declares(Normalize):
    """A model that declares one dimensionless quantity of its own."""

    consumes = ()

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.declare_units()

    @classmethod
    def unit_dimensions(cls, D: int) -> dict[str, UnitDimension | None]:
        return {"probe": None}


class BatchScaled(Normalize):
    """A model whose feature normalization is a recorded, reversible scaling."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.scales: dict[str, torch.Tensor] = {}

    def feature_transform(self, fields: Fields, partition: str) -> None:
        for name in list(fields.observables):
            scale = fields.observables[name].std().clamp_min(1e-12)
            self.scales[name] = scale
            fields.observables[name] = fields.observables[name] / scale

    def feature_inverse(self, fields: Fields, partition: str) -> None:
        for name in list(fields.observables):
            fields.observables[name] = fields.observables[name] * self.scales.pop(name)


@pytest.fixture
def observables() -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    return {
        "density": 1.0 + 0.1 * torch.rand(1, 1, 4, 4, dtype=torch.float64),
        "velocity": 0.05 * torch.rand(1, 2, 4, 4, dtype=torch.float64),
    }


@pytest.fixture
def si_context():
    return case_context(
        compose_case("testing/minimal_compressible", UNIT_VARIANTS["SI"])
    )


# ----------------------------- declaring a model's units ----------------------------- #


def test_a_model_declares_its_units_into_its_context() -> None:
    ctx = grid_context((4, 4))

    model = Declares(context=ctx)

    assert model.context is ctx
    assert ctx.units["probe"].label == "-"


def test_declaring_the_same_units_twice_is_idempotent() -> None:
    ctx = grid_context((4, 4))
    model = Declares(context=ctx)
    entries = dict(ctx.units.items())

    model.declare_units()

    assert dict(ctx.units.items()) == entries


# ------------------------------- the model on a carrier ------------------------------- #


def test_a_model_applies_only_what_is_missing(si_context, observables) -> None:
    """Fields already in the model's units are left exactly as they are."""
    fields = Fields.ephemeral(
        observables=observables, units="lattice", normalization_type="none"
    )
    before = {n: fields.observables[n].clone() for n in fields.observables}

    model = Normalize(context=si_context, normalization_type="none")
    model.consumes = ("observables",)
    applied = model.normalize(fields)

    assert not applied.units and not applied.feature, "no field should be converted"
    for name, original in before.items():
        assert torch.equal(fields.observables[name], original), name


def test_a_model_converts_fields_that_are_not_in_its_units(
    si_context, observables
) -> None:
    fields = Fields.ephemeral(
        observables=observables, units="SI", normalization_type="none"
    )
    density = fields.observables["density"].clone()

    model = Normalize(context=si_context, normalization_type="none")
    model.consumes = ("observables",)
    applied = model.normalize(fields)

    assert "observables" in applied.units
    assert applied.source is si_context, (
        "the fields convert by the context they were given"
    )
    assert fields.units["observables"] == "lattice"
    factor = present(si_context.units["density"].factor)
    assert torch.allclose(fields.observables["density"], density / factor)


def test_denormalize_restores_what_normalize_changed(si_context, observables) -> None:
    fields = Fields.ephemeral(
        observables=observables, units="SI", normalization_type="none"
    )
    before = {n: fields.observables[n].clone() for n in fields.observables}

    model = Normalize(context=si_context, normalization_type="none")
    model.consumes = ("observables",)
    applied = model.normalize(fields)
    model.denormalize(fields, applied)

    assert fields.units["observables"] == "SI"
    for name, original in before.items():
        assert torch.allclose(fields.observables[name], original, rtol=0, atol=1e-12)


def test_a_feature_norm_is_undone_by_the_model_that_applied_it(
    si_context, observables
) -> None:
    fields = Fields.ephemeral(
        observables=observables, units="lattice", normalization_type="none"
    )
    before = {n: fields.observables[n].clone() for n in fields.observables}

    model = BatchScaled(context=si_context, normalization_type="batch")
    model.consumes = ("observables",)
    applied = model.normalize(fields)
    assert "observables" in applied.feature
    assert fields.normalization_type["observables"] == "batch"

    model.denormalize(fields, applied)
    assert fields.normalization_type["observables"] == "none"
    for name, original in before.items():
        assert torch.allclose(fields.observables[name], original, rtol=0, atol=1e-12)


def test_two_models_with_different_targets_do_not_interfere(
    si_context, observables
) -> None:
    """
    The composability rule, stated directly.

    An inner model with its own feature normalization runs inside an outer model's unit
    conversion, and each leaves only its own mark.
    """
    fields = Fields.ephemeral(
        observables=observables, units="SI", normalization_type="none"
    )
    before = {n: fields.observables[n].clone() for n in fields.observables}

    outer = Normalize(context=si_context, normalization_type="none")
    outer.consumes = ("observables",)
    inner = BatchScaled(context=si_context, normalization_type="batch")
    inner.consumes = ("observables",)

    outer_applied = outer.normalize(fields)
    inner_applied = inner.normalize(fields)
    inner.denormalize(fields, inner_applied)

    # The inner model undid its feature norm and left the units alone.
    assert fields.units["observables"] == "lattice"
    assert fields.normalization_type["observables"] == "none"
    assert not inner_applied.units

    outer.denormalize(fields, outer_applied)
    for name, original in before.items():
        assert torch.allclose(fields.observables[name], original, rtol=0, atol=1e-12)


def test_the_base_batch_norm_centres_and_restores(observables) -> None:
    """The default feature transform is real: unit variance out, the input back."""
    ctx = case_context(compose_case("testing/minimal", UNIT_VARIANTS["lattice"]))
    fields = Fields.ephemeral(
        observables=observables, units="lattice", normalization_type="none"
    )
    before = {k: fields.observables[k].clone() for k in fields.observables}

    model = Normalize(context=ctx, normalization_type="batch")
    model.consumes = ("observables",)
    applied = model.normalize(fields)

    assert applied.feature == {"observables"}
    for name in before:
        assert float(fields.observables[name].std()) == pytest.approx(1.0, rel=1e-6)

    model.denormalize(fields, applied)
    for name, original in before.items():
        assert torch.allclose(fields.observables[name], original, atol=1e-12)


def test_an_ephemeral_carrier_inherits_the_frame_it_was_cut_from(observables) -> None:
    """A slice of a lattice-unit field is in lattice units."""
    parent = Fields.ephemeral(
        observables=observables, units="lattice", normalization_type="none"
    )
    child = Fields.ephemeral(
        observables={"density": parent.observables["density"][:, :, :2]}, like=parent
    )
    assert child.units["observables"] == "lattice"


def test_a_probe_built_from_nothing_is_untagged() -> None:
    """Correct for numbers that were never in a frame; converting one raises."""
    probe = Fields.ephemeral(observables={"density": torch.ones(1, 1, 2, 2)})
    assert probe.units == {}


def test_an_untagged_partition_is_refused_rather_than_guessed() -> None:
    """
    Converting numbers that never said what they are would be a guess.

    The tag is only a guarantee if the untagged case is an error; taking the context's
    system as a default would convert an already-lattice field a second time and nothing
    would say so.
    """
    ctx = case_context(compose_case("testing/minimal", UNIT_VARIANTS["SI"]))
    untagged = Fields.ephemeral(
        observables={"density": torch.ones(1, 1, 4, 4, dtype=torch.float64)}
    )
    model = Normalize(context=ctx, normalization_type="none")
    with pytest.raises(UntaggedPartitionError, match="Fields.build"):
        model.normalize(untagged)


def test_a_refused_carrier_leaves_the_context_where_it_was(si_context) -> None:
    """
    A bracket that fails to open moves nothing: the caller's `try` comes after
    `normalize` returns, so a context moved before the refusal would never come back.
    """
    authored = si_context.physics_parameters
    untagged = Fields.ephemeral(
        observables={"density": torch.ones(1, 1, 4, 4, dtype=torch.float64)}
    )
    with pytest.raises(UntaggedPartitionError):
        Normalize(context=si_context, normalization_type="none").normalize(untagged)
    assert not si_context.in_solver_units
    assert si_context.physics_parameters is authored


# ----------------------------- the bracket around a rollout ----------------------------- #
#
# The normalization bracket reads the context and never rebuilds it. Opening and closing
# it converts the carrier and moves the context's grid and parameters into the model's
# units and back: no units table is created or grown. A model nested in another's bracket
# finds the context already moved and leaves it to the bracket that moved it.


def test_normalize_does_not_touch_the_units_table() -> None:
    run_cfg = compose_case("testing/minimal", UNIT_VARIANTS["SI"])
    solver, discretization = build_solver(run_cfg)
    fields = run_initialize(kinetic_solver_of(solver), run_cfg, discretization).fields
    density = fields.observables["density"].clone()
    table = solver.context.units
    entries = dict(table.items())

    applied = solver.normalize(fields)
    assert "observables" in applied.units
    solver.denormalize(fields, applied)

    assert solver.context.units is table
    assert dict(table.items()) == entries
    assert torch.allclose(fields.observables["density"], density, rtol=1e-12, atol=0)


def test_only_the_outer_bracket_moves_and_restores_the_grid() -> None:
    run_cfg = compose_case("testing/minimal", UNIT_VARIANTS["SI"])
    solver, discretization = build_solver(run_cfg)
    fields = run_initialize(kinetic_solver_of(solver), run_cfg, discretization).fields
    context = solver.context
    authored = context.grid

    outer = solver.normalize(fields)
    assert outer.context_units
    assert context.grid is not authored
    assert context.time.fixed_dt == 1.0

    inner = kinetic_solver_of(solver).normalize(fields)
    assert not inner.context_units
    lattice = context.grid
    kinetic_solver_of(solver).denormalize(fields, inner)
    assert context.grid is lattice

    solver.denormalize(fields, outer)
    assert context.grid is authored


@pytest.mark.parametrize("variant", ["SI", "lattice"])
def test_the_outer_bracket_moves_the_parameters_and_brings_them_back(
    variant: str,
) -> None:
    run_cfg = compose_case("testing/minimal_compressible", UNIT_VARIANTS[variant])
    solver, discretization = build_solver(run_cfg)
    fields = run_initialize(kinetic_solver_of(solver), run_cfg, discretization).fields
    ctx = solver.context
    authored = ctx.physics_parameters

    outer = solver.normalize(fields)
    lattice = ctx.physics_parameters
    expected = authored.converted(ctx.units)
    for name, value in tensor_leaves(expected).items():
        assert torch.equal(tensor_leaves(lattice)[name], value), name

    inner = kinetic_solver_of(solver).normalize(fields)
    assert not inner.context_units
    assert ctx.physics_parameters is lattice
    kinetic_solver_of(solver).denormalize(fields, inner)
    assert ctx.physics_parameters is lattice

    solver.denormalize(fields, outer)
    assert ctx.physics_parameters is authored


def test_the_physics_reads_the_context_s_parameters() -> None:
    """No copy on the physics: inside the bracket it sees the solver-unit numbers."""
    run_cfg = compose_case("testing/minimal", UNIT_VARIANTS["SI"])
    solver, discretization = build_solver(run_cfg)
    fields = run_initialize(kinetic_solver_of(solver), run_cfg, discretization).fields
    physics = kinetic_solver_of(solver).physics
    assert physics.physics_parameters is solver.context.physics_parameters
    applied = solver.normalize(fields)
    assert physics.physics_parameters is solver.context.physics_parameters
    solver.denormalize(fields, applied)
    assert physics.physics_parameters is solver.context.physics_parameters


def test_a_patch_inside_the_bracket_survives_its_close() -> None:
    """A driven value is written in the case's units, whichever frame is open."""
    run_cfg = compose_case("testing/minimal_compressible", UNIT_VARIANTS["SI"])
    solver, discretization = build_solver(run_cfg)
    fields = run_initialize(kinetic_solver_of(solver), run_cfg, discretization).fields
    ctx = solver.context
    applied = solver.normalize(fields)
    assert float(
        narrow(ctx.physics_parameters, CompressibleFluidsPhysicsParameters).R_specific
    ) == pytest.approx(1.0)
    patch_parameter(ctx, ("R_specific",), 300.0)
    solver.denormalize(fields, applied)
    assert float(
        narrow(ctx.physics_parameters, CompressibleFluidsPhysicsParameters).R_specific
    ) == pytest.approx(300.0, rel=1e-14)


def test_a_standalone_seed_moves_the_physics_s_derived_values_too() -> None:
    """A seed outside a rollout opens the bracket itself, so what the physics derives
    from the parameters -- the convective reference speed -- follows them in and back
    out."""
    run_cfg = compose_case("testing/minimal_compressible", UNIT_VARIANTS["SI_scaled"])
    solver, discretization = build_solver(run_cfg)
    solver = kinetic_solver_of(solver)
    physical = solver.convection.convection_velocity_ref
    assert physical is not None
    factor = present(solver.context.units["convection_velocity_ref"].factor)
    assert factor != 1.0, "the case must convert the speed for this to mean anything"

    seen: list[float] = []
    build = solver.compute_equilibrium_populations

    def spy(fields):
        seen.append(present(solver.convection.convection_velocity_ref))
        return build(fields)

    solver.compute_equilibrium_populations = spy
    fields = run_initialize(solver, run_cfg, discretization).fields
    solver.seed_populations_from_observables(fields)
    assert seen
    assert seen == [pytest.approx(physical / factor, rel=1e-14)] * len(seen)
    assert solver.convection.convection_velocity_ref == physical


# ----------------------- what a model may leave behind after a step ----------------------- #
#
# The rule is checked on every `Normalize` under a composed solver, for the five LBM
# physics: a carrier leaving a model's `forward` carries the frame it arrived in, and no
# model ever hands another one batch-normalized numbers.


@pytest.mark.parametrize("case", MINIMAL_LBM_CASES)
def test_no_model_changes_the_frame_it_was_given(case: str) -> None:
    run_cfg = compose_case(case)
    solver, discretization = build_solver(run_cfg)
    fields = run_initialize(kinetic_solver_of(solver), run_cfg, discretization).fields
    breaches: list[str] = []

    def watch(model: Normalize) -> None:
        """Record, rather than raise, so one run reports every model that breaks."""
        inner = model.forward
        name = type(model).__name__

        def guarded(*args, **kwargs):
            carried = next(
                (a for a in args if isinstance(a, Fields)), kwargs.get("fields")
            )
            if carried is None:
                return inner(*args, **kwargs)
            before_units = dict(carried.units)
            before_normalization = dict(carried.normalization_type)
            for partition, applied in before_normalization.items():
                if applied != "none":
                    breaches.append(
                        f"{name} was handed {partition!r} already "
                        f"feature-normalized as {applied!r}"
                    )
            try:
                return inner(*args, **kwargs)
            finally:
                if dict(carried.units) != before_units:
                    breaches.append(
                        f"{name} left units {dict(carried.units)!r}, "
                        f"was given {before_units!r}"
                    )
                if dict(carried.normalization_type) != before_normalization:
                    breaches.append(
                        f"{name} left normalization {dict(carried.normalization_type)!r}, "
                        f"was given {before_normalization!r}"
                    )

        model.forward = guarded  # type: ignore[method-assign]

    watched = [
        m for m in solver.modules() if isinstance(m, Normalize) and m is not solver
    ]
    assert watched, f"{case} composed no models to watch"
    for model in watched:
        watch(model)

    with torch.no_grad():
        solver(fields, pred_length=2, save_results=False, record_forecast=False)

    assert not breaches, "\n".join(dict.fromkeys(breaches))


@pytest.mark.parametrize("case", MINIMAL_LBM_CASES)
def test_the_step_runs_in_the_solver_s_own_units(case: str) -> None:
    """
    Every partition a model consumes is tagged, and tagged with the solver's units.

    The entry conversion is the only place the case's system is left behind, so a
    partition still carrying it inside the step would mean a model that never converted
    and a step mixing two frames.
    """
    run_cfg = compose_case(case)
    solver, discretization = build_solver(run_cfg)
    fields = run_initialize(kinetic_solver_of(solver), run_cfg, discretization).fields
    with torch.no_grad():
        solver(fields, pred_length=2, save_results=False, record_forecast=False)
    for partition in solver.consumes:
        assert fields.units[partition] == SOLVER_UNITS, partition
        assert fields.normalization_type[partition] == "none", partition


# ------------------------------- the frame transform, stressed ------------------------------- #
#
# Run under a PHYSICAL unit system on purpose: under a lattice config every factor is
# 1.0, so a broken restore would multiply by one and prove nothing. The non-unit density
# gauge is what gives the conversion something to get wrong.


def test_repeated_forwards_leave_the_parameters_in_the_case_units() -> None:
    """
    Three rollouts in a row must leave the system parameters where they started.

    The frame entry converts from the context, and the exit restores from it; either one
    missing would show up as a parameter drifting by a scale factor per forward. The
    values are pinned absolutely -- the physical snapshot on exit, the physical value
    over the factor inside -- because asserting only that three forwards agree would
    pass if BOTH restores were removed.
    """
    solver = sod_strip(density=2.0, unit_system="SI")
    observables = sod_strip_observables(solver)
    factor = present(solver.context.units["dynamic_viscosity"].factor)
    assert factor != 1.0, f"this test needs a non-unit conversion factor, got {factor}"
    physical = {
        name: value.clone()
        for name, value in tensor_leaves(
            kinetic_solver_of(solver).physics.physics_parameters
        ).items()
    }

    inside: list[float] = []
    enter = kinetic_solver_of(solver).enter_solver_units

    def record_after_entry(*args, **kwargs):
        result = enter(*args, **kwargs)
        inside.append(
            float(
                kinetic_solver_of(solver).physics.physics_parameters.dynamic_viscosity
            )
        )
        return result

    kinetic_solver_of(solver).enter_solver_units = record_after_entry
    for _ in range(3):
        fields = sod_strip_fields(
            solver, observables={k: v.clone() for k, v in observables.items()}
        )
        solver(fields, pred_length=1, save_results=False)
        restored = tensor_leaves(kinetic_solver_of(solver).physics.physics_parameters)
        assert restored.keys() == physical.keys()
        for name, value in physical.items():
            torch.testing.assert_close(restored[name], value, rtol=1e-14, atol=0.0)

    expected = float(physical["dynamic_viscosity"]) / factor
    assert inside == [pytest.approx(expected, rel=1e-14)] * 3


def test_repeated_forwards_give_identical_rollouts() -> None:
    solver = sod_strip(density=2.0, unit_system="SI")
    observables = sod_strip_observables(solver)

    populations = []
    for _ in range(2):
        fields = sod_strip_fields(
            solver, observables={k: v.clone() for k, v in observables.items()}
        )
        dists, _ = forecast_on(solver(fields, pred_length=1, save_results=False))
        populations.append(dists["F"])

    assert torch.equal(populations[0], populations[1])


def test_an_exception_mid_rollout_cannot_corrupt_the_next_forward() -> None:
    """
    A rollout that dies partway still brings the context back to the case's units.

    The exit runs in a ``finally``, so the parameters are physical again after the
    failure, and the next forward converts them once -- not a value already converted by
    the forward that died.
    """
    solver = sod_strip(density=2.0, unit_system="SI")
    observables = sod_strip_observables(solver)
    factor = present(solver.context.units["dynamic_viscosity"].factor)
    assert factor != 1.0
    physical = float(
        kinetic_solver_of(solver).physics.physics_parameters.dynamic_viscosity
    )

    # Kill the first rollout after the frame transform has happened.
    seed = kinetic_solver_of(solver).seed_populations_from_observables

    def explode(*args, **kwargs):
        raise RuntimeError("deliberate mid-rollout failure")

    kinetic_solver_of(solver).seed_populations_from_observables = explode
    with pytest.raises(RuntimeError, match="deliberate"):
        solver(
            sod_strip_fields(
                solver, observables={k: v.clone() for k, v in observables.items()}
            ),
            pred_length=1,
            save_results=False,
        )
    assert not solver.context.in_solver_units
    assert float(
        kinetic_solver_of(solver).physics.physics_parameters.dynamic_viscosity
    ) == pytest.approx(physical, rel=1e-14)

    # The next forward must still see the correct LATTICE value, not one converted twice.
    kinetic_solver_of(solver).seed_populations_from_observables = seed
    seen: list[float] = []
    enter = kinetic_solver_of(solver).enter_solver_units

    def record_after_entry(*args, **kwargs):
        result = enter(*args, **kwargs)
        seen.append(
            float(
                kinetic_solver_of(solver).physics.physics_parameters.dynamic_viscosity
            )
        )
        return result

    kinetic_solver_of(solver).enter_solver_units = record_after_entry
    solver(
        sod_strip_fields(
            solver, observables={k: v.clone() for k, v in observables.items()}
        ),
        pred_length=1,
        save_results=False,
    )
    assert seen == [pytest.approx(physical / factor, rel=1e-14)]


def test_seeding_converts_its_inputs_when_told_to() -> None:
    """
    Observables that arrive in the case's own units must actually be converted.

    In production ``forward`` normalizes before it seeds, so this branch is reached only
    by a caller that hands over physical observables directly. Comparing against seeding
    pre-normalized observables is vacuous on a lattice case, where the conversion is the
    identity and deleting it changes nothing; under a non-unit density gauge the two
    paths can only agree if the conversion happens.
    """
    solver = sod_strip(density=2.0, unit_system="SI")
    physical = sod_strip_observables(solver)
    assert present(solver.context.units["density"].factor) != 1.0, (
        "the gauge must not be unity"
    )

    from_physical = kinetic_solver_of(solver).seed_populations_from_observables(
        sod_strip_fields(solver, observables=dict(physical))
    )
    from_lattice = kinetic_solver_of(solver).seed_populations_from_observables(
        # Already converted, so the carrier says lattice and the seed leaves it be.
        sod_strip_fields(
            solver,
            observables=solver.to_solver_units(dict(physical)),
            units="lattice",
        )
    )
    physics = kinetic_solver_of(solver).physics
    assert physics is not None
    for label in physics.populations.labels:
        torch.testing.assert_close(
            from_physical.dists[label], from_lattice.dists[label], rtol=1e-13, atol=0
        )


def test_acoustic_forwards_leave_the_source_amplitudes_in_the_case_units() -> None:
    """Acoustic source amplitudes (held by the sources law, outside the parameters) are
    the case's again after a forward, and the authored sources are never overwritten, so
    repeated forwards do not double-scale them; and so are the physics' parameters."""
    run_cfg = compose_case(CASE_ACOUSTIC_MONOPOLE)
    apply_periodic_box(run_cfg, (32, 32), steps=3)
    multipole_sources(run_cfg)[0].position = [16, 16]
    apply_si_gauge(run_cfg, density=SI_DENSITY * 2.0)
    solver, discretization = build_solver(run_cfg)
    law = kinetic_solver_of(solver).forcing_term
    assert isinstance(law, MultipoleSourcesLaw)
    authored = tuple(source.model_copy() for source in law.case_sources)
    physical = {
        name: value.clone()
        for name, value in tensor_leaves(
            kinetic_solver_of(solver).physics.physics_parameters
        ).items()
    }

    rollouts = []
    for _ in range(2):
        _, variables = rollout_from_case_initialize(
            solver, run_cfg, discretization, steps=3
        )
        rollouts.append(variables)
        assert law.current_sources is law.case_sources
        assert law.case_sources == authored
        restored = tensor_leaves(kinetic_solver_of(solver).physics.physics_parameters)
        assert restored.keys() == physical.keys()
        for name, value in physical.items():
            assert torch.equal(restored[name], value), name

    for name in ("density", "velocity", "pressure"):
        assert torch.equal(rollouts[0][name], rollouts[1][name]), name
