# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Collect ``drive:`` blocks into the run's runtime-control bindings.

This file is separate from runtime_control.py because it reads the obstacle and source
specs of a case. The runtime-control schema holds no case data.
The run model (:class:`neurde.config.run_models.SolverRunConfig`) calls it when it validates,
so a case from Hydra and a case written in Python fold alike.

A case states how a thing moves next to the thing itself::

    obstacles:
      - kind: Cylinder
        control_id: body
        radius: 12
        drive:
          radius: { type: linear, time: accepted_step, t0: 0, t1: 400, y0: 12, y1: 20 }

The blocks become the tracks and bindings that the engine already runs. There is one driver mechanism and two ways to write it down. A block can also name a track declared under ``runtime_control.tracks``::

          radius: { track: slow_ramp }

A multipole source states its drive the same way, under
``physics.forcing_term.sources[]``. Its drivable names are ``gain``, ``angle`` and
``position``.

See ``docs/utils/runtime-control.qmd``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from neurde.config.components.runtime_control import (
    BindingConfig,
    RuntimeControlConfig,
    TrackConfig,
)

# Which target family a driven name belongs to. `compile_binding_target` parses
# the paths these build. These sets are the half that knows which family a name wants.
POSE_PARAMS = frozenset({"center", "velocity"})
GEOMETRY_PARAMS = frozenset({"radius", "length", "low", "high"})


def _obstacle_target(control_id: str, param: str, axis: str | None) -> str:
    if param in POSE_PARAMS:
        suffix = "" if axis is None else f".{axis}"
        return f"obstacles.{control_id}.pose.{param}{suffix}"
    if param in GEOMETRY_PARAMS:
        suffix = "" if axis is None else f".{axis}"
        return f"geometry.{control_id}.params.{param}{suffix}"
    raise ValueError(
        f"obstacle {control_id!r} cannot drive {param!r}; drivable names are "
        f"{sorted(POSE_PARAMS | GEOMETRY_PARAMS)}"
    )


SOURCE_PARAMS = frozenset({"gain", "angle", "position"})
SOURCES_PREFIX = ("forcing", "params", "sources")


def _source_target(control_id: str, param: str, axis: str | None) -> str:
    if param in SOURCE_PARAMS:
        suffix = "" if axis is None else f".{axis}"
        return f"{'.'.join(SOURCES_PREFIX)}.{control_id}.{param}{suffix}"
    raise ValueError(
        f"source {control_id!r} cannot drive {param!r}; drivable names are "
        f"{sorted(SOURCE_PARAMS)}"
    )


def _split_axis(name: str) -> tuple[str, str | None]:
    """Split a driven name such as ``center.x`` into its name and its axis."""
    head, _, tail = name.partition(".")
    return (head, tail or None)


def collect_obstacle_drivers(
    obstacles: list[dict[str, Any]] | None,
    control: RuntimeControlConfig | None,
) -> RuntimeControlConfig | None:
    """
    Fold the ``drive:`` block of every obstacle into the runtime-control block.

    The function leaves the obstacles as they are. It reads the ``drive`` key and does
    not consume it, so the obstacle specs stay plain data. An obstacle with a drive
    block and no ``control_id`` raises ``ValueError``, and so does a driven name that an
    obstacle cannot drive.

    Args:
        obstacles: The obstacle specs of the case as plain mappings, or None for no
            obstacles.
        control: The ``runtime_control`` block the case declares, or None for none.

    Returns:
        The block that the run uses. It is ``control`` itself when no obstacle drives
        anything. Otherwise it is a copy that carries the collected tracks and bindings.
    """
    return _collect_drivers(
        obstacles, control, owners_name="obstacles", target=_obstacle_target
    )


def collect_source_drivers(
    sources: list[dict[str, Any]] | None,
    control: RuntimeControlConfig | None,
) -> RuntimeControlConfig | None:
    """
    Fold the ``drive:`` block of every multipole source into the runtime-control block.

    The fold works as it does for obstacles, and its errors are the same.

    Args:
        sources: The multipole source specs as plain mappings, or None for no sources.
        control: The ``runtime_control`` block the case declares, or None for none.

    Returns:
        The block that the run uses. It is ``control`` itself when no source drives
        anything. Otherwise it is a copy that carries the collected tracks and bindings.
    """
    return _collect_drivers(
        sources, control, owners_name="sources", target=_source_target
    )


def _holds(declared: TrackConfig, wanted: TrackConfig) -> bool:
    """
    Check that a declared track states what a wanted track states.

    Args:
        declared: The track that the run already holds.
        wanted: The track that a drive asks for.

    Returns:
        ``True`` when *declared* states every field that *wanted* sets, with the same
        value.
    """
    held = declared.model_dump()
    return all(
        key in held and held[key] == value
        for key, value in wanted.model_dump(exclude_unset=True).items()
    )


def _collect_drivers(
    owners: list[dict[str, Any]] | None,
    control: RuntimeControlConfig | None,
    *,
    owners_name: str,
    target: Callable[[str, str, str | None], str],
) -> RuntimeControlConfig | None:
    """
    Fold the drive blocks of *owners* into *control*, for the two public collectors.

    A run folds once when it validates, and again when a dump of it is validated. The
    second fold meets the tracks and bindings of the first. A binding that already
    holds is not written again, so folding twice is folding once. The fold never
    removes what *control* holds, because the tracks and bindings that a case wrote by
    hand look as the fold's own do.

    Args:
        owners: The obstacle or source specs, as plain mappings, or None.
        control: The declared runtime-control block, or None.
        owners_name: The name of the owner list, for error messages.
        target: The function that maps a ``control_id``, a driven name and an axis to a
            binding target.

    Returns:
        The control block the run uses, or ``control`` itself when nothing is driven.

    Raises:
        TypeError: If a ``drive`` is not a mapping.
        ValueError: If an owner has a drive and no ``control_id``, if two drivers claim
            one track name, or if a generated track name is already declared as a
            different track.
    """
    if not owners:
        return control

    base = control if control is not None else RuntimeControlConfig()
    tracks: dict[str, TrackConfig] = {}
    bindings: list[BindingConfig] = []
    for index, owner in enumerate(owners):
        drive = owner.get("drive")
        if not drive:
            continue
        if not isinstance(drive, dict):
            raise TypeError(f"{owners_name}[{index}].drive must be a mapping")
        control_id = owner.get("control_id")
        if not control_id:
            raise ValueError(
                f"{owners_name}[{index}] has a drive block but no control_id; a driver "
                "names the thing it moves, so the id is what the binding targets"
            )
        for name, spec in drive.items():
            param, axis = _split_axis(str(name))
            bound = target(str(control_id), param, axis)
            if isinstance(spec, dict) and "track" in spec:
                binding = BindingConfig(track=str(spec["track"]), target=bound)
                if binding not in base.bindings:
                    bindings.append(binding)
                continue
            track_name = f"{control_id}.{name}"
            if track_name in tracks:
                raise ValueError(f"two drivers claim the track name {track_name!r}")
            wanted = TrackConfig.model_validate(spec)
            binding = BindingConfig(track=track_name, target=bound)
            declared = base.tracks.get(track_name)
            if declared is None:
                tracks[track_name] = wanted
            elif binding not in base.bindings or not _holds(declared, wanted):
                raise ValueError(
                    f"a drive block generated the track name {track_name!r}, which is "
                    "already declared under runtime_control.tracks as another track. "
                    "Rename the declared track, or reference it with "
                    "`drive: {<param>: {track: <name>}}`."
                )
            if binding not in base.bindings:
                bindings.append(binding)

    if not bindings:
        return control
    return base.model_copy(
        update={
            "tracks": {**base.tracks, **tracks},
            "bindings": [*base.bindings, *bindings],
        }
    )


__all__ = ["collect_obstacle_drivers", "collect_source_drivers"]
