# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Unit-system invariance of the solver: the physics cannot depend on the units it is
written in.

One physical problem is written in lattice, SI and CGS units (`tests/support/unit_cases.py`
holds the anchor and the per-case rewrites), under another free density gauge, or at
another resolution, and the recorded rollouts are compared:

- **wiring** -- the units config produces the characteristic scales and per-variable
  factors it should in each system, with no solver stepped;
- **three ways** -- lattice, SI and CGS rollouts of the same lattice state: SI is the
  lattice run scaled bit-exactly (every factor is a power of two), CGS agrees with SI to
  float64 tolerance (its factors, 1e2 and 1e3, are not);
- **gauge** -- density is a free gauge: a power-of-two rescale leaves the physical
  observables bit-exact, whichever physics;
- **resolution** -- scaling length and time together by a power of two, or apart,
  changes no recorded observable once converted back;
- **temperature** -- not a gauge: the compressible equation of state pins it, whatever a
  user supplies, and resolves the gas constant from the unit system;
- **frames** -- a recorded rollout is in one frame, and a component computes the same
  thing from the case's numbers as from the solver's.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from neurde.fields import Fields
from neurde.initialization.loader import run_initialize
from neurde.simulation.access import kinetic_solver_of
from neurde.simulation.rollout_results import forecast_on
from tests.support.assertions import present
from tests.support.cases import (
    SI_DENSITY,
    SI_LENGTH,
    SI_TIME,
)
from tests.support.contexts import patch_parameter, tensor_leaves
from tests.support.sod_strip import sod_strip, sod_strip_fields
from tests.support.solvers import (
    build_solver,
    fresh_solver_for,
    rollout_from_case_initialize,
    solver_default_dtype,
    solver_units,
)
from tests.support.unit_cases import (
    CGS_LENGTH,
    CGS_TIME,
    GAUGE_CASES,
    SI_AIR_R_SPECIFIC,
    THREE_WAY_CASES,
    UNIT_CASES,
    WIRING_CASES,
    ThreeWay,
    cgs_density,
    gauge_rollout,
    resolution_rollout,
    resolution_run,
    si_to_cgs_conversion,
    sod_run_with_gas_constant,
    sod_run_with_user_temperature_scale,
    three_way_rollouts,
    unit_case_run,
    unit_case_solver,
)
from tests.support.units import (
    all_scale_factors,
    driven_factors,
    factors_of,
    population_factors,
)

SOD = UNIT_CASES["sod"]
LATTICE_SCALES = {"mass": 1.0, "length": 1.0, "time": 1.0, "temperature": 1.0}


# ----------------------------------------- wiring ----------------------------------------- #


@pytest.mark.parametrize("case_id", WIRING_CASES)
def test_the_lattice_system_converts_nothing(case_id: str) -> None:
    """Already-normalized configs must not be renormalized: every scale and factor is 1."""
    solver = unit_case_solver(UNIT_CASES[case_id], "lattice")

    assert solver.context.units.conversion.characteristic_scales == LATTICE_SCALES
    for name, factor in factors_of(solver.context.units).items():
        assert factor == 1.0, f"lattice scale factor for {name!r} is {factor}"


@pytest.mark.parametrize("case_id", WIRING_CASES)
def test_si_scales_and_factors_are_the_anchors(case_id: str) -> None:
    """
    The SI table at the power-of-two anchor: hand-computed spot checks, then the full
    table.

    The solver's table is the central vocabulary PLUS the active physics' own names
    (shallow water contributes gravity and height, acoustic its source fields, MHD its
    magnetic quantities), plus the physics' populations, which are DERIVED rather than
    declared: each takes the factor of the quantity its moment reconstructs. The
    solver must not invent a factor that no table declares.
    """
    spec = UNIT_CASES[case_id]
    solver = unit_case_solver(spec, "SI")
    temperature = spec.temperature_scale(SI_LENGTH, SI_TIME)

    scales = solver.context.units.conversion.characteristic_scales
    assert scales["mass"] == SI_DENSITY * SI_LENGTH**spec.dim
    assert scales["length"] == SI_LENGTH
    assert scales["time"] == SI_TIME
    assert scales["temperature"] == temperature
    factors = factors_of(solver.context.units)
    assert factors["density"] == 4.0
    assert factors["velocity"] == 4.0
    assert factors["pressure"] == 64.0
    assert factors["kinematic_viscosity"] == 8.0
    assert factors["temperature"] == temperature
    assert factors["R_specific"] == 16.0 / temperature  # sod: R_lat = 1 by the EOS

    expected = all_scale_factors(scales, spec.dim)
    expected.update(
        population_factors(type(kinetic_solver_of(solver).physics), expected, spec.dim)
    )
    expected.update(driven_factors(unit_case_run(spec, "SI").runtime_control, spec.dim))
    assert {k: factors[k] for k in factors if k in expected} == {
        k: expected[k] for k in expected if k in factors
    }
    assert set(factors) <= set(expected)


@pytest.mark.parametrize("case_id", WIRING_CASES)
def test_cgs_factors_are_the_si_factors_times_the_conversion(case_id: str) -> None:
    """The same physics in cm / g: factors are the SI factors times the conversion."""
    spec = UNIT_CASES[case_id]
    si = unit_case_solver(spec, "SI")
    cgs = unit_case_solver(spec, "CGS")
    temperature = spec.temperature_scale(CGS_LENGTH, CGS_TIME)

    scales = cgs.context.units.conversion.characteristic_scales
    assert scales["mass"] == pytest.approx(
        cgs_density(spec.dim) * CGS_LENGTH**spec.dim, rel=1e-12
    )
    assert scales["length"] == CGS_LENGTH
    assert scales["time"] == CGS_TIME
    # Temperature is pinned, not a gauge: the equation of state's scale (kelvin, shared
    # between the systems) or, for the lattice variance, the velocity unit squared.
    assert scales["temperature"] == pytest.approx(temperature, rel=1e-12)

    oracle = si_to_cgs_conversion(spec.dim, lattice_variance=spec.lattice_variance)
    oracle.update(
        population_factors(type(kinetic_solver_of(cgs).physics), oracle, spec.dim)
    )
    oracle.update(driven_factors(unit_case_run(spec, "CGS").runtime_control, spec.dim))
    si_factors, cgs_factors = (
        factors_of(si.context.units),
        factors_of(cgs.context.units),
    )
    assert set(cgs_factors) == set(si_factors)
    for name in sorted(si_factors):
        assert cgs_factors[name] == pytest.approx(
            si_factors[name] * oracle[name], rel=1e-12
        ), name


# --------------------------------------- three ways --------------------------------------- #


@pytest.fixture(scope="module", params=THREE_WAY_CASES)
def three_way(request: pytest.FixtureRequest) -> ThreeWay:
    """One case run end to end in lattice, SI and CGS (physical config -> IC ->
    rollout)."""
    return three_way_rollouts(UNIT_CASES[request.param])


def test_the_si_rollout_is_the_lattice_rollout_in_si_units(three_way: ThreeWay) -> None:
    """SI reproduces the lattice run bit-exactly: the anchor is a power of two."""
    lattice, si = three_way.recordings["lattice"], three_way.recordings["SI"]

    assert lattice, "the rollout recorded nothing"
    assert si.keys() == lattice.keys()
    for name in sorted(lattice):
        assert torch.equal(si[name], three_way.lattice_recording_in("SI", name)), name


def test_the_cgs_rollout_matches_si_after_the_unit_conversion(
    three_way: ThreeWay,
) -> None:
    si, cgs = three_way.recordings["SI"], three_way.recordings["CGS"]

    assert cgs.keys() == si.keys()
    for name in sorted(si):
        in_si, recorded_si, factor = three_way.cgs_in_si_frame(name)
        torch.testing.assert_close(
            in_si,
            recorded_si,
            rtol=three_way.spec.cgs_rtol,
            atol=three_way.spec.cgs_atol,
            msg=lambda m, name=name, factor=factor: (
                f"{name!r} (conversion factor {factor}): {m}"
            ),
        )


def test_every_dimensional_parameter_reaches_the_same_lattice_value(
    three_way: ThreeWay,
) -> None:
    """
    Every scalar system parameter is the SAME number in the solver's units, whichever
    system the case was written in.

    This guards the physics' physical -> lattice conversion and the case rewrites
    together: if either drifts (a future viscosity or relaxation-time refactor), the
    offending parameter fails by name.
    """
    frames: dict[str, dict[str, torch.Tensor]] = {}
    for system, solver in three_way.solvers.items():
        with solver_units(solver):
            frames[system] = tensor_leaves(
                kinetic_solver_of(solver).physics.physics_parameters
            )

    for name, base in frames["lattice"].items():
        if base.numel() != 1:
            continue
        for system in ("SI", "CGS"):
            other = frames[system].get(name)
            if other is None or other.numel() != 1:
                continue
            assert float(other) == pytest.approx(float(base), rel=1e-12), (
                f"{three_way.spec.id}: {name!r} differs in {system}"
            )


# ---------------------------------------- density gauge ---------------------------------------- #


@pytest.mark.parametrize("case_id", GAUGE_CASES)
def test_density_gauge_invariance_is_bit_exact(case_id: str) -> None:
    """
    Density is a free gauge: the equations are homogeneous in it, so the same physical
    problem under a different power-of-two density scale gives bit-exact identical
    physical observables.

    Cases with an iterative entropic equilibrium or collision run closed-form (polynomial
    equilibrium, plain BGK) because those agree only to their absolute solver tolerance
    (~1e-10). This pins the IC seam: WITHOUT normalizing the initial conditions before
    the equilibrium, the physical observables would differ by the full gauge factor.
    MHD's magnetic field couples through the Lorentz force (``B^2 / density``) and scales
    by ``sqrt(density)``, so its gauge of 4 keeps that an exact power of two.
    """
    spec = UNIT_CASES[case_id]
    baseline = gauge_rollout(spec, spec.gauge_base)
    rescaled = gauge_rollout(spec, present(spec.gauge))

    for name in spec.gauge_keys:
        assert torch.equal(baseline[name], rescaled[name]), (
            f"{case_id}: {name!r} is not invariant under a density gauge change"
        )


@pytest.mark.parametrize("case_id", GAUGE_CASES)
def test_the_consistent_start_keeps_the_density_gauge_to_its_tolerance(
    case_id: str,
) -> None:
    """
    The consistent start stops at a tolerance of 1e-5 of its non-equilibrium part, so
    two gauges can stop it one step apart.

    They then agree to 1e-5 of the field and not to the bit (the Powell source of the
    MHD gave 6e-7 for the velocity).
    """
    spec = UNIT_CASES[case_id]
    baseline = gauge_rollout(spec, spec.gauge_base, equilibrium_start=False)
    rescaled = gauge_rollout(spec, present(spec.gauge), equilibrium_start=False)

    for name in spec.gauge_keys:
        scale = float(baseline[name].abs().max())
        assert float((baseline[name] - rescaled[name]).abs().max()) <= 1e-5 * scale, (
            f"{case_id}: {name!r} moved under a density gauge change"
        )


def test_shallow_water_records_height_not_density() -> None:
    """Shallow water has no free density gauge: its primary field is a length."""
    recorded = gauge_rollout(UNIT_CASES["swe"], 1.0)

    assert "height" in recorded
    assert "density" not in recorded


@pytest.mark.parametrize(
    ("gauge", "system"), [(2.0, "SI"), (0.25, "SI")], ids=["gauge_2", "gauge_quarter"]
)
def test_the_same_lattice_state_rolls_out_identically_under_a_density_gauge(
    gauge: float, system: str
) -> None:
    """
    Gauge invariance end to end, from one lattice state expressed in each gauge's units.

    Everything the confinement work touched sits between that state and the recorded
    output -- the forward-entry conversion, the seeding, the physics frame transform, the
    per-step path -- so if any of it applied a factor asymmetrically the two rollouts
    would diverge. Populations are recorded in the physical frame like every observable,
    so the recorded array carries the leg's own factor; dividing it out recovers the
    lattice trajectory. Bit-exact, not approximate: with a power-of-two gauge every
    factor is exactly representable.
    """
    reference_solver = sod_strip(steps=3)
    reference, _ = forecast_on(
        reference_solver(
            sod_strip_fields(reference_solver),
            pred_length=3,
            save_results=False,
            record_forecast=True,
        )
    )
    solver = sod_strip(steps=3, unit_system=system, density=gauge)
    recorded, _ = forecast_on(
        solver(
            sod_strip_fields(solver),
            pred_length=3,
            save_results=False,
            record_forecast=True,
        )
    )

    lattice = recorded["F"] / present(solver.context.units["F"].factor)
    assert torch.equal(lattice, reference["F"]), (
        f"gauge {gauge} changed the lattice rollout; "
        f"max|diff| = {(lattice - reference['F']).abs().max().item():.3e}"
    )


@pytest.mark.parametrize(
    ("gauge", "system"),
    [(1.0, None), (2.0, "SI"), (0.25, "SI")],
    ids=["lattice", "gauge_2", "gauge_quarter"],
)
def test_a_recorded_rollout_is_in_one_frame_end_to_end(
    gauge: float, system: str | None
) -> None:
    """
    ``Sum_q F`` equals the recorded density, in every unit system.

    The moment identity is true by construction in the lattice frame, so it must survive
    recording. It did not: populations were labelled ``"-"`` and passed through
    unconverted while the observables beside them were denormalized, so an SI file held
    two frames at once and a reader reconstructing the density from the populations
    missed by exactly ``C_rho``, with nothing on disk saying why. Both quantities carry
    the same factor now, so the identity is exact rather than approximate.
    """
    solver = sod_strip(steps=1, unit_system=system, density=gauge)

    dists, variables = forecast_on(
        solver(
            sod_strip_fields(solver),
            pred_length=1,
            save_results=False,
            record_forecast=True,
        )
    )

    population = dists["F"]
    q_axis = next(
        axis
        for axis, size in enumerate(population.shape)
        if size == int(kinetic_solver_of(solver).lattice.Q)
    )
    moment = population.sum(dim=q_axis)
    assert torch.equal(moment.reshape(-1), variables["density"].reshape(-1))


# ----------------------------------------- resolution ----------------------------------------- #


@pytest.mark.parametrize("case_id", ["sod", "swe"])
def test_isotropic_resolution_invariance_is_bit_exact(case_id: str) -> None:
    """
    Spatial and temporal resolution scaled together by a power of two leave every
    observable's scale factor unchanged (the k's cancel: density gauge, velocity L/t,
    temperature L^2 / (R t^2), pressure m L^(2-D) / t^2, shallow water's height, gravity
    and viscosity), so the recorded observables are bit-exact.

    This drives the
    per-dimension ``mass = density L^D`` and the ``T_scale`` derivation at
    ``length = time = k != 1``.
    """
    spec = UNIT_CASES[case_id]
    keys = (
        ("height", "velocity")
        if case_id == "swe"
        else ("density", "velocity", "temperature", "pressure")
    )

    base = resolution_rollout(spec, length=1.0, time=1.0)
    scaled = resolution_rollout(spec, length=2.0, time=2.0)

    for name in keys:
        assert torch.equal(base[name], scaled[name]), (
            f"{name!r} changed under an isotropic resolution rescale"
        )


@pytest.mark.parametrize(
    ("length", "time"), [(2.0, 4.0), (4.0, 2.0)], ids=["slow_time", "fast_time"]
)
def test_length_time_outputs_differ_only_by_the_observable_factors(
    length: float, time: float
) -> None:
    """
    The same lattice state under different length / time scales records outputs that
    differ only by the per-observable factors: bit-exact after converting back.

    The shared state is resumed (which bypasses input normalization) with the physics'
    relaxation matched, so what differs is the output side: non-unit velocity,
    temperature and pressure scales.
    """
    base_run = resolution_run(SOD, length=1.0, time=1.0)
    base_solver, discretization = build_solver(base_run)
    with torch.no_grad(), solver_default_dtype(base_solver):
        initial = run_initialize(
            kinetic_solver_of(base_solver), base_run, discretization
        )
        # The IC is observable-only: it hands over PHYSICAL observables, so seed the
        # lattice-frame populations here -- the resume below feeds the solver an
        # already-converted state on purpose.
        state = kinetic_solver_of(base_solver).seed_populations_from_observables(
            initial.fields, population_corrector=initial.population_corrector
        )

    def resume(solver) -> dict[str, torch.Tensor]:
        # Both solvers must meet the shared state in the same condition: the base one
        # seeded the populations above, which ran its equilibria and left a maxent warm
        # start that belongs to the equilibrium that solved, not to the carrier.
        solver.reset_component_states()
        snapshot = state.replace(
            dists={k: v.clone() for k, v in state.dists.items()},
            mesoscopic={k: v.clone() for k, v in state.mesoscopic.items()},
            observables={k: v.clone() for k, v in state.observables.items()},
        )
        with torch.no_grad():
            _, variables = forecast_on(
                solver(
                    snapshot,
                    pred_length=SOD.steps,
                    save_results=False,
                    record_forecast=True,
                    resume_simulation=True,
                )
            )
        return variables

    base = resume(base_solver)
    unit_solver, _ = build_solver(resolution_run(SOD, length=length, time=time))
    unit = resume(unit_solver)

    factors = factors_of(unit_solver.context.units)
    for name in ("density", "velocity", "temperature", "pressure"):
        assert torch.equal(unit[name] / factors[name], base[name]), (
            f"{name!r} not invariant under a length/time unit change "
            f"(scale factor {factors[name]})"
        )


# ---------------------------------------- temperature ---------------------------------------- #


def test_a_user_temperature_scale_is_ignored_bit_exactly() -> None:
    """
    Temperature is physics-pinned: the compressible physics overrides any user-supplied
    temperature characteristic scale with the equation-of-state one. Two runs that differ
    ONLY in that (ignored) scale are bit-exact identical, the physical temperature
    included: the converse of the density gauge, where the scale is free.
    """
    recorded = {}
    for temperature in (300.0, 7.5e9):  # wildly different: must be ignored
        run_cfg = sod_run_with_user_temperature_scale(temperature)
        solver, discretization = build_solver(run_cfg)
        recorded[temperature] = rollout_from_case_initialize(
            solver, run_cfg, discretization, steps=SOD.steps
        )[1]

    for name in ("density", "velocity", "temperature", "pressure"):
        assert torch.equal(recorded[300.0][name], recorded[7.5e9][name]), (
            f"{name!r} changed with the EOS-overridden user temperature scale"
        )


@pytest.mark.parametrize("temperature", [300.0, 7.5e9])
def test_the_temperature_scale_is_eos_derived(temperature: float) -> None:
    """
    Temperature is NOT a free gauge for thermal LBM: ``T_scale = L^2 / (R t^2)`` so the
    lattice gas constant is 1, whatever temperature scale the user supplied.
    """
    solver = build_solver(sod_run_with_user_temperature_scale(temperature))[0]

    scales = solver.context.units.conversion.characteristic_scales
    assert scales["temperature"] == pytest.approx(
        scales["length"] ** 2 / (1.0 * scales["time"] ** 2)
    )
    assert float(
        kinetic_solver_of(solver).physics.physics_parameters.R_specific
    ) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("system", "gas_constant_inputs"),
    [
        pytest.param("SI", {}, id="si_default_air"),
        pytest.param("SI", {"molar_mass": 0.0289647}, id="si_air_molar_mass"),
        pytest.param("CGS", {"molar_mass": 28.9647}, id="cgs_air_molar_mass"),
    ],
)
def test_the_sod_temperature_scale_is_derived_from_air(
    system: str, gas_constant_inputs: dict[str, Any]
) -> None:
    """
    A gamma-only sod config resolves ``R_specific`` from the default fluid (air), by
    molar mass or by name, so the equation-of-state temperature scale is ``L^2 / (R_air
    t^2)``.

    Kelvin is shared, so SI air and CGS air (molar mass in g/mol,
    ``R_universal_cgs / M_cgs`` with the cm / s length and time) give the SAME scale.
    """
    solver = build_solver(sod_run_with_gas_constant(system, **gas_constant_inputs))[0]

    expected = SI_LENGTH**2 / (SI_AIR_R_SPECIFIC * SI_TIME**2)
    assert solver.context.units.conversion.characteristic_scales[
        "temperature"
    ] == pytest.approx(expected, rel=1e-12)


def test_the_sod_gas_constant_is_one_in_the_lattice_frame_under_si() -> None:
    """``R_specific``'s factor is ``L^2 / (t^2 T)``, so the lattice gas constant ``R_air
    / factor`` is 1 by construction."""
    solver = build_solver(sod_run_with_gas_constant("SI"))[0]

    factor = present(solver.context.units["R_specific"].factor)
    temperature = SI_LENGTH**2 / (SI_AIR_R_SPECIFIC * SI_TIME**2)
    assert factor == pytest.approx(SI_LENGTH**2 / (SI_TIME**2 * temperature), rel=1e-12)
    assert SI_AIR_R_SPECIFIC / factor == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize(
    "gas_constant",
    [{"R_specific": 1.0}, {"fluid": "air"}],
    ids=["explicit_r_specific", "explicit_fluid"],
)
def test_naming_the_gas_constant_input_changes_nothing_under_lattice_units(
    gas_constant: dict[str, float | str],
) -> None:
    """
    The dimensionless sod config is gamma-only, so ``R_specific`` resolves to 1 via
    default air.

    Setting it explicitly, or naming the fluid, must be a strict no-op against the
    default resolution -- bit-exact on every output -- so any SI/CGS difference is
    attributable to unit conversion, never to the config-structure change of naming the
    gas-constant input.
    """

    def recorded(**inputs: Any) -> dict[str, torch.Tensor]:
        run_cfg = sod_run_with_gas_constant("lattice", **inputs)
        solver, discretization = build_solver(run_cfg)
        dists, variables = rollout_from_case_initialize(
            solver, run_cfg, discretization, steps=4
        )
        return {**dists, **variables}

    base = recorded()
    other = recorded(**gas_constant)

    assert other.keys() == base.keys()
    for name in sorted(base):
        assert torch.equal(base[name], other[name]), name


# ------------------------------------------ frames ------------------------------------------ #


def test_levermore_reads_the_lattice_frame_cv() -> None:
    """
    The Levermore G-equilibrium must use the CURRENT (lattice-frame) ``Cv``.

    Entering the solver's units replaces the context's parameters each forward, and the
    equilibrium holds a live view of them; a construction-time snapshot of ``Cv`` would
    freeze the PHYSICAL-frame value. Harmless while ``Cv_phys == Cv_lat == 1`` (every
    dimensionless config, and the SI anchor where R_phys = 1); it breaks any
    physical-unit compressible config (CGS sod: Cv_phys = R / (gamma - 1) = 1e4 against
    Cv_lat = 1). Guarded by patching the context's parameters after construction, which
    stands in for the lattice-frame transform.
    """
    solver = fresh_solver_for("sod/subsonic")
    levermore = kinetic_solver_of(solver).equilibria["G"]
    physics = kinetic_solver_of(solver).physics
    assert (
        levermore.physics_parameters["R_specific"]
        is physics.physics_parameters.R_specific
    ), "the equilibrium must see the physics' parameters"

    def equilibrium() -> torch.Tensor:
        observables = {
            "density": torch.ones(1, 1, 4, 4, dtype=torch.float64),
            "velocity": torch.zeros(1, 2, 4, 4, dtype=torch.float64),
            "temperature": torch.full((1, 1, 4, 4), 1.0 / 3.0, dtype=torch.float64),
        }
        with torch.no_grad():
            fields = Fields.build(
                catalog=None,
                dists={},
                mesoscopic={},
                observables=observables,
                units="lattice",
                normalization_type="none",
            )
            levermore(fields)
        return fields.dists["Geq"]

    base = equilibrium()  # sod: Cv = R / (gamma - 1) = 1
    parameters = physics.physics_parameters
    gamma = float(parameters.specific_heat_ratio)
    # Cv is derived, so the gas constant it follows from is what moves.
    patch_parameter(
        solver.context, ("R_specific",), parameters.R_specific * 2.0 * (gamma - 1.0)
    )

    assert not torch.equal(base, equilibrium()), (
        "Levermore ignored the updated (lattice-frame) Cv: a stale construction-time "
        "snapshot"
    )


def test_a_component_computes_the_same_thing_from_either_frame() -> None:
    """
    A closure agrees whether it was handed the case's numbers or the solver's.

    Embedded, the rollout entry has already converted the carrier, so the component's
    `normalize` finds nothing to do. Standalone -- training on dataset tensors -- the
    carrier arrives in the file's system and the component converts it itself with the
    factors its context holds. Those must be the same computation, or a closure trained
    standalone is not the closure that runs. Run in SI, because under lattice units both
    paths are trivially equal.
    """
    run_cfg = unit_case_run(SOD, "SI", steps=2)
    solver, discretization = build_solver(run_cfg)
    assert solver.context.units.system.name == "SI"
    with torch.no_grad(), solver_default_dtype(solver):
        initial = run_initialize(kinetic_solver_of(solver), run_cfg, discretization)
        embedded = initial.fields
        solver(
            embedded,
            pred_length=1,
            save_results=False,
            population_corrector=initial.population_corrector,
        )
    assert embedded.units["dists"] == "lattice"
    units = solver.context.units
    table = solver.context.units

    def bucket(fields: Fields, partition: str):
        return {
            "dists": fields.dists,
            "mesoscopic": fields.mesoscopic,
            "observables": fields.observables,
            "forcing": fields.forcing,
            "obstacles": fields.obstacles,
            "boundary": fields.boundary,
        }[partition]

    # The same state in the case's own system, as a dataset holds it.
    standalone = embedded.clone()
    for partition in solver.consumes:
        solver.convert_partition(standalone, partition, table, inverse=True)
        standalone.units[partition] = units.system.name
    # The anchor is a power of two, so out and back is exact and any difference below is
    # the component's, not the conversion's.
    round_tripped = standalone.clone()
    for partition in solver.consumes:
        solver.convert_partition(round_tripped, partition, table)
    for partition in solver.consumes:
        for name in bucket(embedded, partition).keys():
            original = bucket(embedded, partition)[name]
            if isinstance(original, torch.Tensor):
                assert torch.equal(bucket(round_tripped, partition)[name], original), (
                    f"{partition}/{name} did not survive the round trip"
                )

    for label, equilibrium in kinetic_solver_of(solver).equilibria.items():
        with torch.no_grad():
            equilibrium(embedded)
            equilibrium(standalone)
        assert standalone.units["dists"] == "SI", (
            f"{label} did not put the carrier back in the frame it received"
        )
        converted = standalone.clone()
        solver.convert_partition(converted, "dists", table)
        torch.testing.assert_close(
            converted.dists[f"{label}eq"],
            embedded.dists[f"{label}eq"],
            rtol=1e-13,
            atol=0,
        )
