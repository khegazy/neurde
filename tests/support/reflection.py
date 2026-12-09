# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The reflection coefficient of a domain face, measured on a plane acoustic pulse.

A line of monopoles at ``SOURCE_X`` makes a plane pulse (a Ricker gain) that travels to the
x-low face under test, reflects and passes a probe on its way back; the x-high end is closed
by a sponge so nothing else returns. The coefficient is the reflected pulse's amplitude
against the incident one at the probe, found by projecting the reflected series onto the
incident one: a signed number, ``+1`` for a rigid wall, ``-1`` for a free surface (``p' = 0``),
``0`` for an absorber.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from neurde.config.common.sources import MultipoleSourceConfig
from neurde.io.dataset.paths import apply_simulation_paths
from tests.support.acoustic_standing_wave import SOUND_SPEED
from tests.support.cases import compose_case, set_multipole_sources
from tests.support.rollout_files import simulate

NX = 300
NY = 8
SOURCE_X = 150
PROBE_X = 75
SPONGE_WIDTH = 100
AMPLITUDE = 1.0e-4
"""Small enough that the fluid is linear."""


def plane_pulse_reflection(face: str, *, frequency: float, tmp_path: Path) -> float:
    """
    The reflection coefficient of the x-low face *face* (``type: neuman``, ``type:

    pressure_outlet, mass: 1.0, tau_floor: 0.55``, ...) for a pulse of *frequency*
    cycles per step, on the acoustic case at the lattice sound speed.
    """
    peak = 1.5 / frequency
    t_incident = peak + (SOURCE_X - PROBE_X) / SOUND_SPEED
    t_reflected = t_incident + 2 * PROBE_X / SOUND_SPEED
    faces = (
        f"Periodic: {{axes: [y]}}, x: {{low: {{{face}}}, high: {{type: neuman, "
        f"absorbing: {{width: {SPONGE_WIDTH}, sigma_max: 0.3}}}}}}"
    )
    run_cfg = compose_case(
        "testing/minimal",
        [
            "io.save_results=true",
            "io.backend=hdf5",
            "++io.async_writer=false",
            f"paths.data_root={tmp_path}",
            f"case.discretization.temporal.grid={int(t_reflected + 3 * peak)}",
            f"case.discretization.spatial.grid=[{NX},{NY}]",
            "~case.boundary_conditions",
            f"+case.boundary_conditions={{{faces}}}",
        ],
    )
    set_multipole_sources(
        run_cfg,
        [
            MultipoleSourceConfig(
                type="monopole",
                control_id=f"line{j}",
                position=[SOURCE_X + 0.5, j + 0.5],  # the middle of the cell
                amplitude=AMPLITUDE,
                width=0.2,
                drive={"gain": {"type": "ricker", "frequency": frequency}},
            )
            for j in range(NY)
        ],
    )
    # The sources are part of what names the data: file it under the run it now is.
    run_cfg = apply_simulation_paths(run_cfg)
    with h5py.File(simulate(run_cfg), "r") as rollout:
        density = np.asarray(rollout["observables/density"])[0, 0]
    series = density[:, PROBE_X, NY // 2] - 1.0
    half_window = int(1.4 * peak)
    incident = series[int(t_incident - half_window) : int(t_incident + half_window)]
    best = 0.0
    for lag in range(-30, 31):
        start = int(t_reflected - half_window) + lag
        reflected = series[start : start + 2 * half_window]
        coefficient = float(reflected @ incident) / float(incident @ incident)
        if abs(coefficient) > abs(best):
            best = coefficient
    return best
