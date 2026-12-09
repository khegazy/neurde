# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The acoustic physics over a layered medium against the exact field, in lattice and
physical units (`docs/notes/research/acoustic_unit_validation.md`, Phases 3 and 4).

Two layers of ``(n, density, tau)`` along the depth, a point source in the upper one, and
receivers on both sides, as `tests.support.acoustic_interface.point_source_error` has them,
in a box 300 cells across so that no periodic image reaches a receiver within the run. A
ramp (a third layer going linearly from one to the other) has no exact field; its speed is
checked against the finite-difference solution of the same medium. Each problem is then
written under the anchors of Phase 4 of the acoustic validation log: the Xia case in SI at 1 m and at 0.5 m
(the interfaces, positions, widths and viscosity rescaled), in CGS, water with a lattice
rest density of 1000, and ramps in air. Every physical run is its lattice twin.
"""

from __future__ import annotations

import dataclasses
import math
from functools import cache

import numpy as np
import pytest
from neurde.simulation.scales import scale_report_of
from neurde.units.validation import check_openlb_parity
from tests.support.acoustic_interface import Medium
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
    exact_pressure,
    fdtd_pressure,
    lattice_viscosity,
    measured_pressure,
    readback,
)
from tests.support.assertions import present
from tests.support.solvers import build_solver, solver_units

DEPTH, LATERAL, SOURCE_DEPTH, INTERFACE = 330, 300, 150, 185
CUBIC = ("solver.interpolation.degree=3",)
"""A fractional link scale is interpolated by the cubic Lagrange kernel (the default
linear one damps a wave of 46 points per wavelength as a Q of 1e4)."""


def two_layers(
    upper: Medium, lower: Medium, *, kernel: tuple[str, ...] = (), ramp: int = 0
) -> AcousticProblem:
    """*upper* over *lower* at cell 185, a source of 0.02 cycles per step 35 cells above
    it, two receivers in the upper layer and three in the lower
    (`point_source_error`'s), 250 steps; with a *ramp*, a 40-cell layer going linearly
    from one to the other."""
    lateral = LATERAL // 2
    return AcousticProblem(
        grid=(DEPTH, LATERAL),
        steps=250,
        frequency=0.02,
        sources=(
            Source(
                "monopole", SOURCE_DEPTH, lateral, 1.0e-4 * upper.density, 2.0 * upper.n
            ),
        ),
        receivers=(
            (SOURCE_DEPTH - 20, lateral + 10),
            (SOURCE_DEPTH, lateral + 35),
            (INTERFACE + 25, lateral),
            (INTERFACE + 40, lateral + 12),
            (INTERFACE + 30, lateral - 15),
        ),
        layers=(upper, lower),
        interfaces=(INTERFACE,),
        kernel=kernel,
        ramp=ramp,
    )


PROBLEMS = {
    "paper": two_layers(Medium(1, tau=1.0), Medium(2, tau=0.6)),
    "density": two_layers(Medium(1), Medium(1, 1.25)),
    "dense": two_layers(Medium(1, 1000.0), Medium(1, 1250.0)),
    "both": two_layers(Medium(1, 1.25), Medium(2, 1.0, 0.6)),
    "fractional": two_layers(Medium(1), Medium(1.5), kernel=CUBIC),
    "fractional-both": dataclasses.replace(
        two_layers(Medium(1.3), Medium(2.7, 1.25), kernel=CUBIC), steps=210
    ),
    "lossy-fractional": two_layers(
        Medium(1, tau=1.0), Medium(1.5, tau=0.6), kernel=CUBIC
    ),
    "speed-ramp": two_layers(Medium(1), Medium(2), kernel=CUBIC, ramp=40),
    "fractional-ramp": two_layers(Medium(1), Medium(1.5), kernel=CUBIC, ramp=40),
    "density-ramp": two_layers(Medium(1), Medium(2, 1.25), kernel=CUBIC, ramp=40),
}
"""
``paper`` is two layers (n = 1 at tau = 1.0 over n = 2 at 0.6); ``dense`` the density
contrast at a lattice rest density of 1000 (water under a gauge of 1); the ramps have no
exact field. ``fractional-both`` stops at 210 steps, where an image across the box's
width at the lower layer's 2.7 lattice speeds would arrive (213).

The ``paper`` layers are those of [@Xia2022, Figs. 7-9].
"""

REL_L2 = {
    "paper": 0.032,
    "density": 0.042,
    "dense": 0.042,
    "both": 0.037,
    "fractional": 0.039,
    "fractional-both": 0.03,
    "lossy-fractional": 0.027,
}
"""Against the exact field, over the five receivers: measured 2.55, 3.28, 3.28, 2.82, 3.05,
2.33 and 2.09 %, each bound about 1.25 times its measure. With the interface's gaps read
at the nearest node (before `neurde.physics_schemes.acoustic.interface`'s gap corrections) they were
3.83, 3.28, 3.28, 2.86, 7.47, 2.02 and 3.43 %: the fractional 1 -> 1.5 was 2.6 times the
integer error. ``fractional-both`` was the lower: its receivers below the interface were
0.03 to 0.10 steps early, which cancelled most of the lattice's own lag (0.08 to 0.12
steps late, as at the receivers above it); with the corrections they are as late as
those above."""

ROUNDOFF_FLOOR = {
    "paper": 3.7e-10,
    "density": 2.1e-10,
    "dense": 2.1e-10,
    "both": 2.2e-10,
    "fractional": 1.9e-10,
    "fractional-both": 2.2e-10,
    "lossy-fractional": 2.4e-10,
    "speed-ramp": 4.4e-10,
    "fractional-ramp": 1.1e-9,
    "density-ramp": 6.2e-10,
}
"""``phi`` of each problem (its densities and amplitude times ``1 + 4 eps``), measured;
a twin agrees within ``max(1e-10, 10 phi)``."""

XIA = Anchor("SI", dx=1.0, dt=5.0e-4, density=1000.0)
"""
The anchor of [@Xia2022, Table 1].

The upper layer of ``n = 1`` is 1154.70 m/s and ``n = 2``
is 2309.40 m/s, so no link of an integer layer is interpolated.
"""
AIR = Anchor("SI", dx=0.02, dt=0.02 / (math.sqrt(3.0) * 343.0), density=1.204)

ANCHORS: dict[str, tuple[Anchor, str]] = {
    "xia": (XIA, "paper"),
    "xia-half": (Anchor("SI", dx=0.5, dt=2.5e-4, density=1000.0), "paper"),
    "xia-cgs": (Anchor("CGS", dx=100.0, dt=5.0e-4, density=100.0), "paper"),
    "xia-both": (XIA, "both"),
    "xia-fractional": (XIA, "fractional"),
    "xia-fractional-both": (XIA, "fractional-both"),
    "xia-lossy-fractional": (XIA, "lossy-fractional"),
    "water": (
        Anchor("SI", dx=0.5, dt=0.5 / (math.sqrt(3.0) * 1480.0), density=1.0),
        "dense",
    ),
    "rounding": (
        Anchor("SI", dx=0.77, dt=0.77 / (math.sqrt(3.0) * 1500.0), density=1000.0),
        "paper",
    ),
    "air-speed-ramp": (AIR, "speed-ramp"),
    "air-fractional-ramp": (AIR, "fractional-ramp"),
    "air-density-ramp": (AIR, "density-ramp"),
}
"""
SL1 (``xia``), SL2 (``xia-half``: every length halved in metres, the interface at 92.5
m, the frequency and the source's rate doubled, the viscosity halved), SL3a (the
fractional ones), SL4 (``water``), SL5 (the ramps) and SL6 (``xia-cgs``).

``rounding`` has cells of 0.77 m, on which the interface at 185 cells, 142.45 m, comes
back an ulp above node 185 (F8 of the log).
"""


@cache
def measured(problem: str, anchor: str = "lattice") -> np.ndarray:
    """The receivers' pressure of *problem* in *anchor*'s units (the lattice by
    default)."""
    units = LATTICE if anchor == "lattice" else ANCHORS[anchor][0]
    return measured_pressure(PROBLEMS[problem], units)[1]


@pytest.mark.parametrize("problem", list(PROBLEMS))
def test_no_receiver_hears_a_periodic_image_within_the_run(problem: str) -> None:
    """
    The clean window of REF Eq.

    20, every path at the fastest layer's speed.
    """
    assert clean_records(PROBLEMS[problem]) >= PROBLEMS[problem].steps


@pytest.mark.parametrize("anchor", list(ANCHORS))
def test_a_layered_case_in_any_unit_system_holds_the_lattice_numbers_it_states(
    anchor: str,
) -> None:
    """
    The factors, the layers' link scales, densities and viscosities, the interface in
    cells and the source, against the hand arithmetic (REF §6 items 1-8), and whether its
    links are whole: an integer layer authored in metres per second must not become a
    fractional one (REF §2.5); a ramp's cells are fractional between them.
    """
    units, name = ANCHORS[anchor]
    problem = PROBLEMS[name]
    solver, _ = build_solver(acoustic_run(problem, units))

    pairs = readback(solver, problem, units)
    with solver_units(solver):
        whole = solver.context.grid.link_frame.has_whole_links

    assert {
        key: held
        for key, (held, stated) in pairs.items()
        if not math.isclose(held, stated, rel_tol=1e-12, abs_tol=1e-300)
    } == {}
    assert whole == (
        not problem.ramp
        and all(float(layer.n).is_integer() for layer in problem.layers)
    )


def test_a_layered_report_holds_the_viscosity_the_case_states_and_the_one_it_relaxes_over() -> (
    None
):
    """The report's ``nu_l`` is the case's, as in a uniform medium; the viscosity the
    collision time is taken over, ``nu / n^2`` of the layer with the least, is its own
    entry, and the OpenLB relation holds for that one."""
    solver, _ = build_solver(acoustic_run(PROBLEMS["paper"]))
    ambient = PROBLEMS["paper"].layers[0]

    report = scale_report_of(solver)
    stated = lattice_viscosity(ambient)
    relaxed = min(
        lattice_viscosity(layer) / layer.n**2 for layer in PROBLEMS["paper"].layers
    )

    assert report.lattice["nu_l"] == pytest.approx(stated, rel=1e-12)
    assert report.lattice["nu_relax_l"] == pytest.approx(relaxed, rel=1e-12)
    assert report.lattice["nu_relax_l"] < report.lattice["nu_l"]
    assert present(check_openlb_parity(report)).status == "PASS"


@pytest.mark.slow
@pytest.mark.parametrize("anchor", list(ANCHORS))
def test_a_layered_run_in_physical_units_is_its_lattice_twin(anchor: str) -> None:
    """The pressure in the case's units over ``C_p`` is the lattice run's (acoustic
    validation log, S3)."""
    units, name = ANCHORS[anchor]

    in_units = measured(name, anchor) / units.pressure

    np.testing.assert_allclose(
        in_units,
        measured(name),
        rtol=0.0,
        atol=max(1e-10, 10.0 * ROUNDOFF_FLOOR[name]) * np.abs(measured(name)).max(),
    )


@pytest.mark.slow
@pytest.mark.parametrize("problem", list(REL_L2))
def test_a_point_source_over_an_interface_follows_the_exact_field(problem: str) -> None:
    """The reflectivity field of the two layers (acoustic validation log, L2, L3, L5),
    Kelvin-Voigt where a layer relaxes at a tau far from 1/2."""
    result = compare(measured(problem), exact_pressure(PROBLEMS[problem]))

    assert result.rel_l2 < REL_L2[problem]


@pytest.mark.slow
def test_a_fractional_interface_is_as_accurate_as_a_whole_one() -> None:
    """
    Acoustic validation log, L3: over ``n = 1.5`` the field may be at most 1.5 times as
    far from the exact one as over ``n = 2``.

    It is 1.05 times (3.05 against 2.90 %). It
    was 2.6 times while a point in the half cell before the interface was read at the
    node behind it (the receivers below were 0.75 steps late); the gap corrections of
    `neurde.physics_schemes.acoustic.interface` remove that.
    """
    fractional = compare(measured("fractional"), exact_pressure(PROBLEMS["fractional"]))
    whole = two_layers(Medium(1), Medium(2), kernel=CUBIC)
    integer = compare(measured_pressure(whole)[1], exact_pressure(whole))

    assert fractional.rel_l2 < 1.5 * integer.rel_l2


RAMP_FDTD = 0.03
"""The physics against the finite-difference solution over a 40-cell speed ramp: measured
2.3 % (1 -> 2) and 1.1 % (1 -> 1.5); on the same medium without a ramp the two differ by
0.86 % (homogeneous) and 3.2 % (an interface), each 3 to 4 % from the exact field. It was
6.7 % while each step departed the cell's own n back (F7 of the log)."""


@pytest.mark.slow
@pytest.mark.parametrize("problem", ["speed-ramp", "fractional-ramp"])
def test_a_point_source_over_a_ramp_follows_the_finite_difference_field(
    problem: str,
) -> None:
    """Acoustic validation log, L4a: a speed ramp at constant density, against `fdtd` on
    the same grid."""
    result = compare(measured(problem), fdtd_pressure(PROBLEMS[problem]))

    assert result.rel_l2 < RAMP_FDTD
    assert abs(result.shift) < 0.15


SWEEP_TWIN = 1.0e-8
"""``10 phi`` of the noisiest layered problem (the fractional ramp's 1.1e-9),
rounded."""

CONTRASTS = (
    (2.0, 1.0),
    (1.5, 0.5),
    (3.0, 2.0),
    (2.0, 1.3),
    (1.5, 1.0),
    (3.0, 0.7),
    (2.0, 0.5),
    (1.5, 2.0),
)
"""``(n, density ratio)`` of the lower layer against the upper, one per restatement: the
first is the SL8 example of the acoustic validation log that found F8."""

SWEEP_EXACT = (0.004, 0.0014, 0.032, 0.0015, 0.0064, 0.0102, 0.0032, 0.0015)
"""
Each restatement's lattice twin against the exact field over its clean window (REF Eq.

20: 110, 128, 92, 110, 128, 92, 110 and 128 of 150 records, the periodic image coming
back through the faster lower layer), about 1.25 times what was measured: 0.30, 0.11,
2.53, 0.12, 0.51, 0.81, 0.25 and 0.12 %. To be tightened with the rest
(`acoustic_validation_tolerances_to_tighten.md`).
"""


@pytest.mark.slow
@pytest.mark.parametrize(
    ("restatement", "contrast", "exact_budget"),
    list(zip(RESTATEMENTS, CONTRASTS, SWEEP_EXACT, strict=True)),
)
def test_any_physical_restatement_of_two_layers_is_its_lattice_twin(
    restatement: Restatement, contrast: tuple[float, float], exact_budget: float
) -> None:
    """Acoustic validation log, SL8: a small box of two layers, the lower ``n = 2, 1.5``
    or ``3`` times the upper's and half to twice as dense, written in another unit
    system: the readback holds (an integer ``n`` stays whole, every node is in its
    layer), the run is its lattice twin, and the twin follows the exact field until the
    periodic image arrives (S4)."""
    anchor = restatement.anchor
    rest = restatement.lattice_density
    link_scale, density_ratio = contrast
    upper = Medium(1.0, rest, restatement.tau)
    lower = Medium(link_scale, rest * density_ratio, restatement.tau)
    problem = AcousticProblem(
        grid=(121, 121),
        steps=150,
        frequency=0.02,
        sources=(Source("monopole", 40, 60, 1.0e-4 * rest, 2.0),),
        receivers=((30, 70), (80, 60), (90, 75)),
        layers=(upper, lower),
        interfaces=(60,),
        kernel=CUBIC,
    )
    solver, in_units = measured_pressure(problem, anchor)
    _, twin = measured_pressure(problem)
    ambient = 0.0 if anchor.p_ref is None else anchor.p_ref
    pairs = readback(solver, problem, anchor)
    with solver_units(solver):
        whole = solver.context.grid.link_frame.has_whole_links

    assert all(
        math.isclose(held, stated, rel_tol=1e-12, abs_tol=1e-300)
        for held, stated in pairs.values()
    ), pairs
    assert whole == link_scale.is_integer()
    np.testing.assert_allclose(
        (in_units - ambient) / anchor.pressure,
        twin,
        rtol=0.0,
        atol=SWEEP_TWIN * np.abs(twin).max(),
    )
    clean = clean_records(problem)
    assert compare(twin[:clean], exact_pressure(problem)[:clean]).rel_l2 < exact_budget
