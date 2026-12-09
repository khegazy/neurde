# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The acoustic cases of [@Xia2022] through the simulate driver and the file it writes
(`docs/notes/research/acoustic_unit_validation.md`, Phase 5).

A case written in SI runs the initializer, the recorder and the HDF5 writer that the
harness of `tests.support.acoustic_units` does not. Here the file is read back: its metadata
and clock, its pressure against the harness's run of the same problem (the same lattice
numbers, so to roundoff), and against the exact field in SI. The cases are reduced to a
321-cell box with their sponges, and keep the Ricker track's own delay of ``1.5 / f``
(60 ms at 25 Hz, a start from about -1e-8), which the harness states as its ``lead``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import h5py
import numpy as np
import pytest
from neurde.io.rollout.attrs import (
    CHARACTERISTIC_SCALES_ATTR,
    UNITS_ATTR,
)
from tests.support.acoustic_interface import Medium
from tests.support.acoustic_units import (
    AcousticProblem,
    Anchor,
    Source,
    compare,
    exact_pressure,
    measured_pressure,
)
from tests.support.optimal_grid import (
    compose_after_optimal_derived,
    derive_optimal_grid_file,
    resolved_grid,
    resolved_time,
)
from tests.support.rollout_files import simulate, written_rollout

XIA = Anchor("SI", dx=1.0, dt=5.0e-4, density=1000.0)
"""1 m, 0.5 ms, 1000 kg/m^3 (per m^2 in 2-D): the cases' own units."""
GRID, STEPS, CENTRE = 321, 300, 160
FREQUENCY = 25.0 * XIA.dt
"""25 Hz at 0.5 ms: 0.0125 cycles per step, 46 points per wavelength."""
AMPLITUDE = 2000.0 * XIA.dt / XIA.density
"""The cases' 2000 kg/(m^2 s) in lattice units: 1e-3 per step."""
SPONGE_ALLOWANCE = 0.002
"""The sponges' reflection (below 3e-5, `test_units_free_space`), and the wake the
4-cell-thick shell of the box past them returns, over 300 steps: the free-space field is
0.045 % off before the pulse reaches a sponge (150 steps) and 0.13 % after."""

REDUCED = (f"case.discretization.spatial.grid=[{GRID},{GRID}]",)


def homogeneous() -> AcousticProblem:
    """The reduced `acoustic/xia-homogeneous` in lattice units: tau = 0.8, the source at
    the centre, receivers 20 to 41 cells from it."""
    return AcousticProblem(
        grid=(GRID, GRID),
        steps=STEPS,
        frequency=FREQUENCY,
        sources=(Source("monopole", CENTRE, CENTRE, AMPLITUDE, 2.0),),
        receivers=(
            (CENTRE + 20, CENTRE),
            (CENTRE, CENTRE + 30),
            (CENTRE - 25, CENTRE + 25),
            (CENTRE + 40, CENTRE - 10),
        ),
        layers=(Medium(1.0, 1.0, 0.8),),
        boundary="sponge",
        lead=1.5,
    )


def layered() -> AcousticProblem:
    """The reduced `acoustic/xia-layered`: n = 1 at tau = 1.0 over n = 2 at 0.6, the
    interface at 170 m, the source 40 m above it."""
    depth, lateral = 130, CENTRE
    return AcousticProblem(
        grid=(GRID, GRID),
        steps=STEPS,
        frequency=FREQUENCY,
        sources=(Source("monopole", depth, lateral, AMPLITUDE, 2.0),),
        receivers=(
            (depth - 20, lateral + 10),
            (depth, lateral + 35),
            (195, lateral),
            (210, lateral + 12),
            (200, lateral - 15),
        ),
        layers=(Medium(1.0, 1.0, 1.0), Medium(2.0, 1.0, 0.6)),
        interfaces=(170,),
        boundary="sponge",
        lead=1.5,
    )


def receivers_of(rollout: Path, problem: AcousticProblem) -> np.ndarray:
    """The recorded pressure at *problem*'s receivers, ``(steps, receivers)``."""
    with h5py.File(rollout, "r") as file:
        pressure = np.asarray(file["observables/pressure"])[0, 0]
    return np.stack([pressure[:, d, y] for d, y in problem.receivers], axis=1)


@pytest.mark.slow
def test_the_homogeneous_case_writes_the_field_its_units_say(tmp_path: Path) -> None:
    """
    Acoustic validation log, P1.

    The file says what it holds: the fluctuation pressure, SI, the four
    characteristic scales of 1 m, 0.5 ms and 1000 kg/m^2; its clock is ``(i + 1) dt``; its
    pressure is the harness's run of the same problem to roundoff, and the exact
    Kelvin-Voigt field of tau = 0.8 to the lattice's error and the sponges'.
    """
    problem = homogeneous()
    rollout = written_rollout(
        "acoustic/xia-homogeneous",
        *REDUCED,
        "case.physics.forcing_term.sources.0.position={cell:[160,160]}",
        tmp_path=tmp_path,
        steps=STEPS,
    )
    with h5py.File(rollout, "r") as file:
        attributes = dict(file.attrs)
        clock = np.asarray(file["time/time"])
    recorded = receivers_of(rollout, problem)

    assert attributes["pressure_convention"] == "fluctuation_referenced"
    assert json.loads(attributes[UNITS_ATTR])["system"] == "SI"
    assert json.loads(attributes[CHARACTERISTIC_SCALES_ATTR]) == pytest.approx(
        {"mass": 1000.0, "length": 1.0, "time": 5.0e-4, "temperature": 1.0}
    )
    np.testing.assert_allclose(
        clock, (np.arange(STEPS) + 1) * XIA.dt, rtol=1e-14, atol=0.0
    )
    np.testing.assert_allclose(
        recorded,
        measured_pressure(problem, XIA)[1],
        rtol=0.0,
        atol=1e-9 * np.abs(recorded).max(),
    )
    assert compare(recorded, exact_pressure(problem, XIA)).rel_l2 < SPONGE_ALLOWANCE


@pytest.mark.slow
def test_the_layered_case_writes_the_field_of_its_layers(tmp_path: Path) -> None:
    """Acoustic validation log, P2: the same through `acoustic/xia-layered`, the
    interface moved to 170 m, at the layered field's error (3.8 % on the larger box of
    `test_units_layered`)."""
    problem = layered()
    rollout = written_rollout(
        "acoustic/xia-layered",
        *REDUCED,
        "case.physics.forcing_term.sources.0.position={cell:[130,160]}",
        "case.physics.parameters.medium.interfaces=[170.0]",
        tmp_path=tmp_path,
        steps=STEPS,
    )
    recorded = receivers_of(rollout, problem)

    np.testing.assert_allclose(
        recorded,
        measured_pressure(problem, XIA)[1],
        rtol=0.0,
        atol=1e-9 * np.abs(recorded).max(),
    )
    assert compare(recorded, exact_pressure(problem, XIA)).rel_l2 < 0.05


@pytest.mark.slow
def test_a_grid_derived_for_the_homogeneous_case_carries_its_field(
    tmp_path: Path,
) -> None:
    """Acoustic validation log, P3: `optimize_grid` on the Xia case over a 320 m domain
    (its ``discretization.spatial.length``) at 32 points per wavelength derives 222
    cells of 320/222 m and ``dt = dx sqrt(theta_0) / c``, so ``n`` stays 1 and ``tau =
    1/2 + 200 dt / dx^2 / theta_0``; the case run on that grid, its source on the node
    nearest the centre, follows the exact field at that resolution."""
    sound_speed = 2000.0 / math.sqrt(3.0)
    extra = [
        "~case.discretization.spatial",
        "~case.discretization.temporal.resolution",
        "+case.discretization.optimal={"
        f"feature_length: {sound_speed / 25.0!r}, sound_speed: {sound_speed!r}, "
        "points_per_feature: 32}",
        "+case.discretization.spatial={length: [320.0, 320.0]}",
    ]
    plan, _ = derive_optimal_grid_file(
        "acoustic/xia-homogeneous", tmp_path, extra_overrides=extra
    )
    grid = resolved_grid(plan.result.plan)
    cells = math.ceil(32 * 320.0 / (sound_speed / 25.0))
    dx = 320.0 / cells
    dt = dx * math.sqrt(1.0 / 3.0) / sound_speed
    tau = 0.5 + 200.0 * dt / dx**2 * 3.0
    centre = cells // 2
    run_cfg = compose_after_optimal_derived(
        "acoustic/xia-homogeneous",
        "simulate",
        tmp_path,
        *extra,
        "io.save_results=true",
        "++io.async_writer=false",
        f"paths.data_root={tmp_path}",
        f"case.discretization.temporal.grid={STEPS}",
        f"case.physics.forcing_term.sources.0.position={{cell:[{centre},{centre}]}}",
    )
    problem = AcousticProblem(
        grid=(cells, cells),
        steps=STEPS,
        frequency=25.0 * dt,
        sources=(Source("monopole", centre, centre, 2000.0 * dt / 1000.0, 2.0 / dx),),
        receivers=((centre + 14, centre), (centre, centre + 20), (centre - 12, centre)),
        layers=(Medium(1.0, 1.0, tau),),
        boundary="sponge",
        lead=1.5,
    )
    anchor = Anchor("SI", dx=dx, dt=dt, density=1000.0)

    assert grid.counts == (cells, cells)
    assert grid.dx == pytest.approx(dx, rel=1e-12)
    assert resolved_time(plan.result.plan).dt == pytest.approx(dt, rel=1e-12)
    recorded = receivers_of(simulate(run_cfg), problem)
    assert compare(recorded, exact_pressure(problem, anchor)).rel_l2 < 0.02
