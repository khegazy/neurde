# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The speed at which a run's runtime control moves its obstacles.

A moving obstacle is a boundary that moves through the gas. The physics can follow it
only while it is slower than the physics carries: the realizability window of the
lattice at the obstacle's Mach number. The grid derivation needs that speed before any
solver exists. So the file reads it off the tracks that drive an obstacle's centre or
geometry, by sampling them.

``neurde/runtime/optimize_grid.py`` imports it. It is separate from ``engine.py`` because
it runs before any solver exists.
"""

from __future__ import annotations

import numpy as np

from neurde.config.components.runtime_control import RuntimeControlConfig
from neurde.config.tracks import (
    TimeBase,
    Track,
    TrackKind,
    build_tracks,
)
from neurde.runtime.control.targets import (
    GeometryParamTarget,
    ObstaclePoseTarget,
    compile_binding_target,
)
from neurde.units.optimal import ObstacleSpeeds

SAMPLES = 4096
"""Points a track is sampled at over the span in which it changes."""


def _peak_speed(track: Track) -> float:
    """The largest ``|dy/dclock|`` of a track over the span where it changes."""
    if track.ends_at is None:
        raise ValueError(
            f"track {track.name!r} drives an obstacle and does not say when it stops "
            "changing, so its peak speed is unknown: state the obstacle's Mach number "
            "in discretization.optimal.obstacle_mach"
        )
    clock = np.linspace(0.0, track.ends_at, SAMPLES)
    values = np.array(
        [np.atleast_1d(track.kind.function(float(c), **track.params)) for c in clock]
    )
    return float(np.max(np.abs(np.diff(values, axis=0)) / np.diff(clock)[:, None]))


def peak_obstacle_speeds(
    control: RuntimeControlConfig | None,
    kinds: dict[str, TrackKind],
    *,
    spatial_ndim: int,
) -> ObstacleSpeeds:
    """
    Find the fastest that the control moves an obstacle.

    The function covers every enabled binding that drives an obstacle's centre or
    geometry, such as ``obstacles.<id>.pose.center`` and ``geometry.<id>.params``. It
    separates the speeds by the clock of the track. A track that does not say when it
    stops changing is refused with a ``ValueError``.

    Args:
        control: The authored runtime control, or ``None`` for a run without one.
        kinds: The track types in scope, by name.
        spatial_ndim: Number of spatial axes of the run, 1 to 3.

    Returns:
        The peak speed per unit of physical time and per accepted step, in the case's
        length units. Both are 0 when nothing drives an obstacle.
    """
    if control is None:
        return ObstacleSpeeds()
    tracks = build_tracks(control, kinds)
    peaks: dict[TimeBase, float] = {"physical_time": 0.0, "accepted_step": 0.0}
    for binding in control.bindings:
        if not binding.enabled or binding.track is None:
            continue
        target = compile_binding_target(binding.target, spatial_ndim=spatial_ndim)
        drives_obstacle = isinstance(target, GeometryParamTarget) or (
            isinstance(target, ObstaclePoseTarget) and target.kind == "center"
        )
        track = tracks[binding.track]
        if not drives_obstacle or not track.enabled:
            continue
        peaks[track.time_base] = max(peaks[track.time_base], _peak_speed(track))
    return ObstacleSpeeds(peaks["physical_time"], peaks["accepted_step"])
