# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The acoustic physics in free space against the exact field, in lattice and physical
units (`docs/notes/research/acoustic_unit_validation.md`, Phases 1 and 2).

One problem is stated once, in lattice units (`tests.support.acoustic_units`), and written
into the case under an anchor: a cell, a step and a density gauge in SI or CGS. Its lattice
numbers are the same in every anchor, so the run in physical units must be its lattice
twin times the pressure factor ``C_p`` (to the roundoff floor of the perturbation, ``phi``
below), and both must follow the exact field (`neurde.reference.acoustic.solve`, solved in
the same units) to the lattice's own error. A unit defect fails the first comparison at
any resolution; a defect of the physics fails the second, and the convergence test tells
it from dispersion, which falls with the square of the cell and extrapolates away.

The amplitudes keep ``rho' / rho_0`` near 1e-4 at the receivers: the physics is nonlinear
at ``O(|u| / c_s)``, and at ten times that the error of a converged field does not fall
below 0.28 % (measured on the convergence problem; 0.025 % at this amplitude).
"""

from __future__ import annotations

import dataclasses
import math
from functools import cache
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import torch
from tests.support.acoustic_interface import Medium
from tests.support.acoustic_reference import ricker
from tests.support.acoustic_standing_wave import SOUND_SPEED, THETA_0
from tests.support.acoustic_units import (
    LATTICE,
    RESTATEMENTS,
    AcousticProblem,
    Anchor,
    Restatement,
    Source,
    acoustic_run,
    clean_records,
    compare,
    convergence_level,
    exact_pressure,
    measured_pressure,
    readback,
    richardson,
    state_at_rest,
)
from tests.support.reflection import plane_pulse_reflection
from tests.support.solvers import build_solver, rollout_from_observables

CENTRE = 80


def free_space(
    kind: Literal["monopole", "dipole"] = "monopole",
    *,
    tau: float = 0.505,
    density: float = 1.0,
) -> AcousticProblem:
    """
    A Gaussian source of width 2 at the centre of a periodic 161-cell box, a Ricker
    wavelet of 0.02 cycles per step (29 points per wavelength) and receivers 14 to 26
    cells away; a dipole along the depth is read on its axis, at 45 degrees and on its
    null line.

    The periodic images arrive at step 280, past the 215 steps.
    """
    receivers = (
        ((94, 80), (80, 100), (65, 95), (90, 56))
        if kind == "monopole"
        else ((100, 80), (60, 80), (94, 94), (80, 100), (80, 60))
    )
    amplitude = (1.0e-4 if kind == "monopole" else 1.0e-5) * density
    return AcousticProblem(
        grid=(161, 161),
        steps=215,
        frequency=0.02,
        sources=(Source(kind, CENTRE, CENTRE, amplitude, 2.0),),
        receivers=receivers,
        layers=(Medium(1.0, density, tau),),
    )


PROBLEMS = {
    "monopole": free_space(),
    "dipole": free_space("dipole"),
    "lossy": free_space(tau=0.8),
    "dense": free_space(density=1000.0),
}
"""``dense`` is the water anchor's problem: a lattice rest density of 1000 under a gauge
of 1, the density the physics linearizes about not being the gauge."""

XIA = Anchor("SI", dx=1.0, dt=5.0e-4, density=1000.0)
"""[@Xia2022, Table 1]: 1 m, 0.5 ms, 1000 kg/m^3 (per m^2 in 2-D)."""
AIR = Anchor("SI", dx=0.02, dt=0.02 / (math.sqrt(3.0) * 343.0), density=1.204)

ANCHORS: dict[str, tuple[Anchor, str]] = {
    "xia": (XIA, "monopole"),
    "xia-dipole": (XIA, "dipole"),
    "xia-lossy": (XIA, "lossy"),
    "xia-gauge-1": (dataclasses.replace(XIA, density=1.0), "monopole"),
    "air": (AIR, "monopole"),
    "air-dipole": (AIR, "dipole"),
    "air-ambient": (dataclasses.replace(AIR, p_ref=101325.0), "lossy"),
    "water": (
        Anchor("SI", dx=0.5, dt=0.5 / (math.sqrt(3.0) * 1480.0), density=1.0),
        "dense",
    ),
    "power-of-two": (Anchor("SI", dx=2.0, dt=0.5, density=4.0), "monopole"),
    "xia-cgs": (Anchor("CGS", dx=100.0, dt=5.0e-4, density=100.0), "monopole"),
    "xia-cgs-dipole": (Anchor("CGS", dx=100.0, dt=5.0e-4, density=100.0), "dipole"),
}
"""Every anchor of Phase 2 of the acoustic validation log (A1 to A7) and the problem it
restates; ``xia- cgs`` is the Xia anchor in centimetres and grams, a 2-D density per
area (1000 kg/m^2 is 100 g/cm^2)."""

ROUNDOFF_FLOOR = {
    "monopole": 1.1e-10,
    "dipole": 7.8e-10,
    "lossy": 2.7e-11,
    "dense": 2.2e-10,
}
"""
``phi`` of each problem: the largest change of its receivers' pressure, over their
largest value, when every density and amplitude of the lattice twin is multiplied by ``1
+ 4 eps`` (measured; within 2.5 times the random-walk estimate ``sqrt(215) eps /
max(rho' / rho_0)``).

A twin agrees within ``max(1e-10, 10 phi)``.
"""

REL_L2 = {"monopole": 0.02, "dipole": 0.018, "lossy": 0.0025, "dense": 0.02}
"""The lattice's own error against the exact field at 29 points per wavelength, over every
receiver series: measured 1.61 %, 1.43 %, 0.19 % and 1.61 % (dispersion, and the
Kelvin-Voigt layer's losses at tau = 0.8)."""

GAIN = 0.01
"""``|gain - 1|``: measured 0.6 % for the monopole, 0.04 % for the dipole."""
SHIFT = 0.15
"""Records the measured series may lag the exact one by: the source's clock is the
records' (measured 0.09; a half step early or late is 6 to 9 % of error)."""


@cache
def measured(problem: str, anchor: str = "lattice") -> np.ndarray:
    """The receivers' pressure of *problem* in *anchor*'s units (the lattice by
    default)."""
    units = LATTICE if anchor == "lattice" else ANCHORS[anchor][0]
    return measured_pressure(PROBLEMS[problem], units)[1]


@cache
def exact(problem: str, anchor: str = "lattice") -> np.ndarray:
    """The exact pressure of *problem* at its receivers, in *anchor*'s units."""
    units = LATTICE if anchor == "lattice" else ANCHORS[anchor][0]
    return exact_pressure(PROBLEMS[problem], units)


@pytest.mark.parametrize("anchor", ["lattice", *ANCHORS])
def test_a_case_written_in_any_unit_system_holds_the_lattice_numbers_it_states(
    anchor: str,
) -> None:
    """The conversion factors, the unit table, the parameters, the sources and the gain
    of the built solver, against the hand arithmetic of the anchor (REF §6 items 1-8): a
    physical run computes the lattice numbers of its problem only if each of these is
    right, and a disagreement names the conversion that is not."""
    units, name = (LATTICE, "monopole") if anchor == "lattice" else ANCHORS[anchor]
    problem = PROBLEMS[name]
    solver, _ = build_solver(acoustic_run(problem, units))

    pairs = readback(solver, problem, units)

    assert {
        key: held
        for key, (held, stated) in pairs.items()
        if not math.isclose(held, stated, rel_tol=1e-12, abs_tol=1e-300)
    } == {}


@pytest.mark.parametrize(
    "anchor",
    [
        pytest.param(name, marks=pytest.mark.slow) if name == "xia-lossy" else name
        for name in ANCHORS
    ],
)
def test_the_exact_field_in_physical_units_is_the_lattice_one_times_the_pressure_factor(
    anchor: str,
) -> None:
    """``p_phys = C_p p_lattice`` for the exact reference itself (REF §2.3), so that the
    physics' comparison with it in physical units is the lattice one."""
    units, name = ANCHORS[anchor]

    in_units = exact(name, anchor)

    np.testing.assert_allclose(
        in_units / units.pressure,
        exact(name),
        rtol=0.0,
        atol=1e-10 * np.abs(exact(name)).max(),
    )


@pytest.mark.slow
@pytest.mark.parametrize("anchor", list(ANCHORS))
def test_a_run_in_physical_units_is_its_lattice_twin(anchor: str) -> None:
    """The pressure in the case's units, less the ambient pressure the case states and
    over ``C_p``, is the lattice run's (acoustic validation log, S3, S5, S6): the
    source's amplitude, place, width and clock, the viscosity, the density the physics
    linearizes about and the recorder's factor all converted."""
    units, name = ANCHORS[anchor]
    ambient = 0.0 if units.p_ref is None else units.p_ref

    in_units = (measured(name, anchor) - ambient) / units.pressure

    np.testing.assert_allclose(
        in_units,
        measured(name),
        rtol=0.0,
        atol=max(1e-10, 10.0 * ROUNDOFF_FLOOR[name]) * np.abs(measured(name)).max(),
    )


@pytest.mark.slow
@pytest.mark.parametrize("anchor", ["lattice", *ANCHORS])
def test_the_physics_follows_the_exact_field_in_every_unit_system(anchor: str) -> None:
    """The source in full, at its own time, and the lattice's dispersion (acoustic
    validation log, S4)."""
    units, name = (LATTICE, "monopole") if anchor == "lattice" else ANCHORS[anchor]
    ambient = 0.0 if units.p_ref is None else units.p_ref

    result = compare(measured(name, anchor) - ambient, exact(name, anchor))

    assert result.rel_l2 < REL_L2[name]
    assert abs(result.gain - 1.0) < GAIN
    assert abs(result.shift) < SHIFT


@pytest.mark.slow
def test_a_dipole_is_silent_on_its_null_line() -> None:
    """The force of a dipole along the depth radiates along it and nothing across it:
    the field on the lateral axis is the lattice's anisotropy alone (measured 1e-4 of
    the on-axis amplitude at the same distance)."""
    amplitude = np.abs(measured("dipole")).max(axis=0)
    on_axis, null = amplitude[0], amplitude[3:]

    assert null.max() < 0.02 * on_axis


KELVIN_VOIGT = {0.8: 0.003, 1.0: 0.026}
"""The physics against the Kelvin-Voigt field of its relaxation time at 29 points per
wavelength: measured 0.19 % at tau = 0.8 (Q = 21) and 2.13 % at tau = 1.0 (Q = 8). The
second is the Burnett floor of REF §1.3: BGK and Kelvin-Voigt agree to first order in
``omega tau_p = 1 / (2 Q)`` and differ at the second, mostly in phase (Viggen 2011, *Phil.
Trans. R. Soc. A* 369, 2246, Eq. 2.6)."""


@pytest.mark.slow
@pytest.mark.parametrize("tau", list(KELVIN_VOIGT))
def test_the_losses_are_those_of_the_time_scale(tau: float) -> None:
    """
    BGK at ``tau`` is a Kelvin-Voigt fluid of ``eta = 2 nu = 2 c^2 (tau - 1/2)`` (REF
    Eq. 10), whose mass source also drives ``-eta lap q`` (REF §1.2): the physics follows
    that field to its floor, and the lossless one is many times further.
    """
    problem = free_space(tau=tau)
    lossless = dataclasses.replace(problem, layers=(Medium(1.0, 1.0, 0.5),))
    _, series = measured_pressure(problem)

    kelvin_voigt = compare(series, exact_pressure(problem)).rel_l2
    acoustic = compare(series, exact_pressure(lossless)).rel_l2

    assert kelvin_voigt < KELVIN_VOIGT[tau]
    assert acoustic > 5.0 * kelvin_voigt


LEVEL_BUDGET = {1: 0.06, 2: 0.015, 4: 0.0035}
"""The error of each level against the exact field: measured 4.9 %, 1.15 % and 0.27 %."""

EXTRAPOLATED = 0.001
"""
``eps_ext`` of the acoustic validation log's T1b: three times the 0.025 % measured here
in lattice units, floored at 0.1 %.

A unit defect does not fall with the cell and survives here; the dispersion falls as its
square and does not.
"""


@pytest.mark.slow
@pytest.mark.parametrize("units", ["lattice", "SI"])
def test_the_scheme_converges_at_second_order_to_the_exact_field(units: str) -> None:
    """
    Three resolutions of one physical problem, with the observed order [@Roache1994].

    The error is Richardson-extrapolated, in lattice units and in SI,
    where every level is its own anchor: 4, 2 and 1 cm cells of air at 343 m/s
    (acoustic validation log, S7). Measured order 2.10, extrapolated error 0.025 % in both.
    """
    levels, reference = [], None
    for refinement in (1, 2, 4):
        problem = convergence_level(refinement)
        dx = 0.04 / refinement
        anchor = (
            LATTICE
            if units == "lattice"
            else Anchor("SI", dx=dx, dt=dx / (math.sqrt(3.0) * 343.0), density=1.204)
        )
        assert clean_records(problem) == problem.steps
        _, series = measured_pressure(problem, anchor)
        records = np.arange(1, 181) * refinement - 1
        series = series[records] / anchor.pressure
        exact_series = exact_pressure(problem)[records]

        assert compare(series, exact_series).rel_l2 < LEVEL_BUDGET[refinement]
        levels.append(series)
        reference = exact_series if reference is None else reference

    assert reference is not None
    observed = richardson(levels, reference)
    assert observed.order > 1.6
    assert observed.extrapolated_error < EXTRAPOLATED


@pytest.mark.slow
def test_the_departure_from_linearity_is_quadratic_in_the_amplitude() -> None:
    """
    The equilibrium is quadratic in ``u`` and the sources carry ``q u``, so doubling
    the.

    amplitude is linear only to ``O(|u| / c_s)`` (REF §5 item 9): the residual
    ``p(2A) - 2 p(A)`` grows four times when the amplitude doubles.
    """

    def series(amplitude: float) -> np.ndarray:
        problem = free_space()
        source = dataclasses.replace(problem.sources[0], amplitude=amplitude)
        return measured_pressure(dataclasses.replace(problem, sources=(source,)))[1]

    one, two, four = series(1.0e-3), series(2.0e-3), series(4.0e-3)

    ratio = np.linalg.norm(four - 2.0 * two) / np.linalg.norm(two - 2.0 * one)
    assert ratio == pytest.approx(4.0, abs=0.6)


@pytest.mark.slow
def test_a_monopole_and_a_dipole_at_one_point_superpose() -> None:
    """
    A monopole and a dipole at one point superpose [@Xiao2025, Case 5].

    They are the sum of the two exact fields within the larger of their budgets, and the
    physics' residual from the sum of its own two runs is the nonlinearity, four times
    larger when both double.
    """
    problem = free_space()
    monopole, dipole = problem.sources[0], free_space("dipole").sources[0]

    def run(*sources: Source, scale: float = 1.0) -> np.ndarray:
        scaled = tuple(
            dataclasses.replace(s, amplitude=s.amplitude * scale) for s in sources
        )
        return measured_pressure(dataclasses.replace(problem, sources=scaled))[1]

    both = run(monopole, dipole)
    residual = np.linalg.norm(both - run(monopole) - run(dipole))
    doubled = np.linalg.norm(
        run(monopole, dipole, scale=2.0)
        - run(monopole, scale=2.0)
        - run(dipole, scale=2.0)
    )
    combined = dataclasses.replace(problem, sources=(monopole, dipole))

    assert compare(both, exact_pressure(combined)).rel_l2 < REL_L2["monopole"]
    assert doubled / residual == pytest.approx(4.0, abs=0.6)


@pytest.mark.slow
@pytest.mark.parametrize("frequency", [0.01, 0.02, 0.04])
def test_a_sponge_reflects_far_less_than_the_weakest_interface(
    frequency: float, tmp_path: Path
) -> None:
    """
    The 60-cell sponge of the Xia cases on a Neumann face, hit by a plane pulse at 15 to
    58 points per wavelength (`tests.support.reflection`): measured below 3e-5, against
    the 0.11 of the weakest interface the layered tests resolve (densities 1 and 1.25).

    The bare Neumann face reflects -0.26: it is not the rigid wall of the reference.
    """
    face = "type: neuman, absorbing: {width: 60, sigma_max: 0.3}"

    assert abs(plane_pulse_reflection(face, frequency=frequency, tmp_path=tmp_path)) < (
        1.0e-3
    )


@pytest.mark.slow
def test_a_box_closed_by_sponges_is_free_space() -> None:
    """
    The free-space problem in a 241-cell box with the Xia sponges on every face, run
    past the step a hard face would have returned the pulse to the receivers (434),
    against the unbounded exact field: within the free-space budget, the sponge's own
    reflection being below 1e-4.
    """
    problem = dataclasses.replace(
        free_space(),
        grid=(241, 241),
        steps=450,
        sources=(dataclasses.replace(free_space().sources[0], depth=120, lateral=120),),
        receivers=((134, 120), (120, 140), (105, 135), (130, 96)),
        boundary="sponge",
    )
    _, series = measured_pressure(problem)

    assert compare(series, exact_pressure(problem)).rel_l2 < REL_L2["monopole"]


SWEEP_GRID = 101
SWEEP_OFFSETS = ((12, 0), (0, -12), (9, 9))
SWEEP_TWIN = 1.0e-8
"""``10 phi`` of the noisiest free-space problem (the dipole's 7.8e-10), rounded up: a
restatement's density and gauge change the rounding of every step, not the
arithmetic."""
SWEEP_EXACT = 0.06
"""The lattice's error at 16 points per wavelength, the coarsest restated (4.9 % at 19
on the convergence problem), with tau at most 0.8, Q of 11 or more at 24 points per
wavelength, above the Burnett floor."""


@pytest.mark.slow
@pytest.mark.parametrize("restatement", RESTATEMENTS)
def test_any_physical_restatement_of_a_small_problem_is_its_lattice_twin(
    restatement: Restatement,
) -> None:
    """A small free-space problem written in another unit system (acoustic validation
    log, S8): the readback holds, the run is its lattice twin, and both follow the exact
    field."""
    anchor = restatement.anchor
    rest = restatement.lattice_density
    centre = SWEEP_GRID // 2
    problem = AcousticProblem(
        grid=(SWEEP_GRID, SWEEP_GRID),
        steps=170,
        frequency=SOUND_SPEED / restatement.points_per_wavelength,
        sources=(Source("monopole", centre, centre, 1.0e-4 * rest, 2.0),),
        receivers=tuple((centre + a, centre + b) for a, b in SWEEP_OFFSETS),
        layers=(Medium(1.0, rest, restatement.tau),),
    )
    solver, in_units = measured_pressure(problem, anchor)
    _, twin = measured_pressure(problem)
    ambient = 0.0 if anchor.p_ref is None else anchor.p_ref
    pairs = readback(solver, problem, anchor)

    assert all(
        math.isclose(held, stated, rel_tol=1e-12, abs_tol=1e-300)
        for held, stated in pairs.values()
    ), pairs
    np.testing.assert_allclose(
        (in_units - ambient) / anchor.pressure,
        twin,
        rtol=0.0,
        atol=SWEEP_TWIN * np.abs(twin).max(),
    )
    assert compare(twin, exact_pressure(problem)).rel_l2 < SWEEP_EXACT


def restated_box(restatement: Restatement, **changes: object) -> AcousticProblem:
    """A small uniform box of *restatement*'s medium with one monopole, as *changes*
    amend it."""
    rest = restatement.lattice_density
    problem = AcousticProblem(
        grid=(41, 41),
        steps=10,
        frequency=SOUND_SPEED / restatement.points_per_wavelength,
        sources=(Source("monopole", 20, 20, 1.0e-4 * rest, 2.0),),
        receivers=((25, 20),),
        layers=(Medium(1.0, rest, restatement.tau),),
    )
    return dataclasses.replace(problem, **changes)


@pytest.mark.parametrize("restatement", RESTATEMENTS)
def test_a_restated_build_holds_what_it_states_and_reports_nothing_unexpected(
    restatement: Restatement,
) -> None:
    """Built, not run: the readback holds, the seeded state included (REF §6 item 9: the
    density ``rho_0``, no momentum and the variance ``theta_0`` in the solver's units),
    and the strict startup report has no WARN or FAIL (item 16; the run's report states
    no tau to warn about)."""
    problem = restated_box(restatement)
    solver, _ = build_solver(acoustic_run(problem, restatement.anchor))
    pairs = readback(solver, problem, restatement.anchor)
    report = solver.normalization_report

    assert all(
        math.isclose(held, stated, rel_tol=1e-12, abs_tol=1e-300)
        for held, stated in pairs.values()
    ), pairs
    assert report is not None
    assert [(r.name, r.status) for r in report.results if r.status != "PASS"] == []


@pytest.mark.parametrize("restatement", RESTATEMENTS)
def test_every_acoustic_name_comes_back_from_the_solvers_units(
    restatement: Restatement,
) -> None:
    """Acoustic validation log, S9: a source rate, a source force, an interface position
    and a momentum, case -> solver -> case, are what they were to 1e-12."""
    solver, _ = build_solver(
        acoustic_run(restated_box(restatement), restatement.anchor)
    )
    values = {
        name: torch.rand(1, 2, 3, 3, dtype=torch.float64) * scale
        for name, scale in (
            ("q", restatement.anchor.amplitude("monopole")),
            ("F_src", restatement.anchor.amplitude("dipole")),
            ("interface_position", restatement.anchor.dx),
            (
                "momentum_density",
                restatement.anchor.density * restatement.anchor.velocity,
            ),
        )
    }

    back = solver.to_case_units(solver.to_solver_units(dict(values)))

    for name, value in values.items():
        torch.testing.assert_close(back[name], value, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("restatement", RESTATEMENTS)
def test_a_periodic_run_without_sources_keeps_its_mass_and_momentum_in_any_units(
    restatement: Restatement,
) -> None:
    """
    Acoustic validation log, S9: the collision and the stream conserve mass and momentum, in every unit
    system of the restatements: a bump of 10 % in density moving at 3 % of the sound
    speed, in a 24-cell periodic box whose one source is silent, for 40 steps.
    """
    anchor = restatement.anchor
    problem = restated_box(
        restatement,
        grid=(24, 24),
        steps=40,
        sources=(Source("monopole", 12, 12, 0.0, 2.0),),
    )
    solver, _ = build_solver(acoustic_run(problem, anchor))
    x = torch.arange(24, dtype=torch.float64)
    xx, yy = torch.meshgrid(x, x, indexing="ij")
    bump = torch.exp(-((xx - 12.0) ** 2 + (yy - 12.0) ** 2) / 18.0)
    rest = restatement.lattice_density * anchor.density

    out = rollout_from_observables(
        solver,
        {
            "density": (rest * (1.0 + 0.1 * bump))[None, None],
            "velocity": torch.stack(
                [0.03 * SOUND_SPEED * anchor.velocity * bump, torch.zeros_like(bump)]
            )[None],
            "temperature": torch.full(
                (1, 1, 24, 24), THETA_0 * anchor.temperature, dtype=torch.float64
            ),
        },
        steps=40,
        record_observables=["density", "velocity"],
    )
    mass = out["density"].sum(dim=(-2, -1))
    momentum = (out["density"] * out["velocity"]).sum(dim=(-2, -1))

    torch.testing.assert_close(mass, mass[..., :1].expand_as(mass), rtol=1e-10, atol=0)
    torch.testing.assert_close(
        momentum,
        momentum[..., :1].expand_as(momentum),
        rtol=0,
        atol=1e-10 * float(mass[..., 0].max()) * anchor.velocity,
    )


@pytest.mark.slow
@pytest.mark.parametrize("restatement", RESTATEMENTS[:3])
def test_a_box_closed_by_sponges_is_its_lattice_twin_in_any_units(
    restatement: Restatement,
) -> None:
    """REF §6 item 10: a sponge's width (cells) and strength (a fraction per step) are
    the same numbers in every unit system, so a box closed by the Xia sponges, written
    in another system, is its lattice twin to roundoff while the pulse is absorbed."""
    problem = restated_box(
        restatement,
        grid=(161, 161),
        steps=220,
        sources=(
            Source("monopole", 80, 80, 1.0e-4 * restatement.lattice_density, 2.0),
        ),
        receivers=((100, 80), (80, 110), (130, 130)),
        boundary="sponge",
    )
    _, in_units = measured_pressure(problem, restatement.anchor)
    _, twin = measured_pressure(problem)
    ambient = 0.0 if restatement.anchor.p_ref is None else restatement.anchor.p_ref

    np.testing.assert_allclose(
        (in_units - ambient) / restatement.anchor.pressure,
        twin,
        rtol=0.0,
        atol=SWEEP_TWIN * np.abs(twin).max(),
    )


REGIME = 1.0e-3
"""REF §6 item 13: the largest ``|u| / c`` wherever the convergence of the acoustic
validation log's T1b is scheduled; measured 1.6e-4 at the coarsest level."""


def test_the_convergence_problem_stays_linear() -> None:
    """The coarsest level of H2 keeps its flow below ``1e-3`` of the sound speed, where
    the nonlinearity is below its error (REF §6 item 13)."""
    problem = convergence_level(1)
    solver, _ = build_solver(acoustic_run(problem))

    out = rollout_from_observables(
        solver,
        state_at_rest(problem),
        steps=problem.steps,
        record_observables=["velocity"],
    )

    assert float(out["velocity"].norm(dim=1).max()) / SOUND_SPEED < REGIME


@pytest.mark.parametrize("restatement", RESTATEMENTS)
def test_a_driven_source_delivers_the_trapezoid_of_its_gain_in_any_units(
    restatement: Restatement,
) -> None:
    """
    REF §6 item 14 in every restatement: a periodic box keeps its mass, so what the
    density gains in a step is what the source delivered.

    The record after step ``n``
    has gained ``A sum(profile) (g(n) + g(n + 1)) / 2``, the trapezoid of the gain ``g``
    ([@Xiao2025, Eqs. 17-18], `multipole_source`), with ``A`` the lattice
    amplitude and ``profile = exp(-ln 2 r^2 / w^2)`` on every node; in the case's units
    it is that times the density factor. The lattice version is
    `test_exact_field.py::test_a_driven_source_delivers_the_trapezoid_of_its_gain_at_every_time_scale`.
    """
    anchor = restatement.anchor
    problem = restated_box(restatement, grid=(48, 48), steps=140)
    source = dataclasses.replace(problem.sources[0], depth=24, lateral=24)
    problem = dataclasses.replace(problem, sources=(source,))
    solver, _ = build_solver(acoustic_run(problem, anchor))

    out = rollout_from_observables(
        solver,
        state_at_rest(problem, anchor),
        steps=problem.steps,
        record_observables=["density"],
    )
    gained = np.diff(out["density"][0, 0].sum(dim=(-2, -1)).numpy())
    wavelet, _ = ricker(problem.frequency, problem.lead)
    gain = wavelet(torch.arange(1, problem.steps + 1, dtype=torch.float64)).numpy()
    cells = np.arange(48) - 24
    profile = np.exp(
        -np.log(2.0) * (cells[:, None] ** 2 + cells[None, :] ** 2) / source.width**2
    )
    expected = (
        anchor.density * source.amplitude * profile.sum() * 0.5 * (gain[:-1] + gain[1:])
    )

    assert np.abs(gained - expected).max() < 1e-9 * np.abs(expected).max()
