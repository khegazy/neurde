# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The compiled form of the authored bindings and the evaluation of one control step.

The file compiles each binding into typed slots, evaluates the tracks into slot scalars,
derives rates and groups the scalars into a :class:`BindingApplyPlan`.

This file is separate from ``engine.py`` because the evaluation needs tracks and numbers
and no solver. ``engine.py`` imports the compile and evaluate functions, and
``apply_plan.py`` imports the plan.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from neurde.config.components.runtime_control import BindingConfig, DeriveMode
from neurde.runtime.control.bindings import expand_vector_binding
from neurde.runtime.control.targets import (
    BindingTarget,
    BoundaryFaceTarget,
    ForcingParamTarget,
    GeometryParamTarget,
    ObstaclePoseTarget,
    compile_binding_slots,
    compile_binding_target,
)

if TYPE_CHECKING:
    from neurde.config.tracks import Track


@dataclass
class CompiledBinding:
    """
    An authored binding compiled to typed slots once, at config load.

    Args:
        root_target: The authored dotted target, before a vector expands into axes.
        track: Name of the track that supplies the value, or ``None`` for a constant.
        value: The constant value, or ``None`` when a track supplies it.
        derive: ``"ddt"`` sets the slots to the rate of change of the value, and
            ``"none"`` sets them to the value itself.
        enabled: Whether the binding is evaluated.
        slots: The typed target of each scalar leaf of the target, by the dotted key
            under which the value is logged and kept for resume.
    """

    root_target: str
    track: str | None = None
    value: float | None = None
    derive: DeriveMode = "none"
    enabled: bool = True
    slots: dict[str, BindingTarget] = field(default_factory=dict)

    def raw(
        self, tracks: dict[str, Track], *, t: float, accepted_step: int
    ) -> float | tuple[float, ...]:
        """
        Read the value that the binding states at a step.

        Args:
            tracks: The run's tracks by name.
            t: Time in the case's units.
            accepted_step: The accepted step number.

        Returns:
            The constant, or the sample of the track. A vector track gives a tuple.

        Raises:
            ValueError: If the binding has no track and no value.
            KeyError: If the track is not one of *tracks*.
        """
        if self.value is not None and self.track is None:
            return self.value
        if self.track is None:
            raise ValueError(f"binding {self.root_target!r} has no track or value")
        track = tracks.get(self.track)
        if track is None:
            raise KeyError(
                f"binding {self.root_target!r} references unknown track {self.track!r}"
            )
        return track.value(t=t, accepted_step=accepted_step)

    def values_of(self, raw: float | tuple[float, ...]) -> dict[str, float]:
        """
        Spread a value over the slots of the binding.

        Args:
            raw: The value that `raw` read.

        Returns:
            The value of each slot, by its key.

        Raises:
            ValueError: If a scalar is given and the binding has several slots.
        """
        if isinstance(raw, tuple):
            return expand_vector_binding(self.root_target, raw)
        if len(self.slots) != 1:
            raise ValueError(
                f"binding {self.root_target!r} requires a vector track "
                f"(got scalar sample)"
            )
        return {next(iter(self.slots)): raw}

    @property
    def center_key(self) -> str | None:
        """The key of the centre that a ``ddt`` of a pose velocity differences."""
        if self.derive != "ddt" or ".pose.velocity" not in self.root_target:
            return None
        return self.root_target.replace(".pose.velocity", ".pose.center")


def compile_binding(binding: BindingConfig, *, spatial_ndim: int) -> CompiledBinding:
    """
    Compile one authored binding into its typed slots.

    Args:
        binding: The authored binding.
        spatial_ndim: Number of spatial axes of the run, 1 to 3.

    Returns:
        The compiled binding.
    """
    slots = dict(compile_binding_slots(binding.target, spatial_ndim=spatial_ndim))
    return CompiledBinding(
        root_target=binding.target,
        track=binding.track,
        value=binding.value,
        derive=binding.derive,
        enabled=binding.enabled,
        slots=slots,
    )


def _compile_binding_overrides(
    overrides: dict[str, float],
    *,
    spatial_ndim: int,
) -> dict[str, float]:
    """Validate the keys of the discrete ``set`` overrides at apply time."""
    validated: dict[str, float] = {}
    for path, val in overrides.items():
        compile_binding_slots(path, spatial_ndim=spatial_ndim)
        validated[path] = val
    return validated


@dataclass
class BindingApplyPlan:
    """
    The structured patches for one accepted step, built from the slot values.

    Every value is in the case's units, and ``apply_plan.py`` converts it before it
    reaches a consumer. A rate is the change of a value over ``dt`` since the previous
    step, and it is 0 on the first step.

    Args:
        obstacle_centers: Driven centre of each obstacle, by obstacle id and axis name.
        obstacle_velocities: Wall velocity of each obstacle, by obstacle id and axis
            name. An obstacle with a driven centre and no stated velocity gets the rate
            of the centre.
        geometry_params: Driven parameters of each geometry, by geometry id and flat
            parameter name (``radius`` or ``low.x``).
        geometry_wall_vels: Wall velocity of a box geometry, by geometry id and axis
            name. It is the rate of the driven ``low`` or ``high`` corner.
        geometry_radius_dots: Rate of the driven radius, by geometry id.
        wall_velocities_only: Wall velocities driven on obstacles whose centre is not,
            such as a lid that slides. The plan sets it when it has velocities and no
            centres.
        forcing_params: Driven forcing knobs, by target.
        boundary_faces: Driven face values, by ``(axis, side)`` and then by flat
            parameter name.
    """

    obstacle_centers: dict[str, dict[str, float]] = field(default_factory=dict)
    obstacle_velocities: dict[str, dict[str, float]] = field(default_factory=dict)
    geometry_params: dict[str, dict[str, float]] = field(default_factory=dict)
    geometry_wall_vels: dict[str, dict[str, float]] = field(default_factory=dict)
    geometry_radius_dots: dict[str, float] = field(default_factory=dict)
    wall_velocities_only: dict[str, dict[str, float]] = field(default_factory=dict)
    forcing_params: dict[ForcingParamTarget, float] = field(default_factory=dict)
    boundary_faces: dict[tuple[str, str], dict[str, float]] = field(
        default_factory=dict
    )

    @property
    def needs_fields(self) -> bool:
        """Whether applying the plan writes to the fields carrier."""
        return bool(
            self.obstacle_centers
            or self.wall_velocities_only
            or self.geometry_params
            or self.forcing_params
            or self.boundary_faces
        )


def _build_apply_plan(
    slot_values: dict[str, float],
    *,
    slot_targets: dict[str, BindingTarget],
    last_abs: dict[str, float],
    dt: float,
) -> BindingApplyPlan:
    """Group the evaluated slot scalars into consumer batches."""
    plan = BindingApplyPlan()
    seen_keys = set(slot_values)

    for key, value in slot_values.items():
        target = slot_targets.get(key)
        if target is None:
            raise KeyError(f"unknown binding slot {key!r}")
        if isinstance(target, ObstaclePoseTarget):
            bucket = (
                plan.obstacle_centers
                if target.kind == "center"
                else plan.obstacle_velocities
            )
            bucket.setdefault(target.obstacle_id, {})[target.axis] = value
            continue
        if isinstance(target, ForcingParamTarget):
            plan.forcing_params[target] = value
            continue
        if isinstance(target, BoundaryFaceTarget):
            flat = (
                target.param
                if target.component is None
                else f"{target.param}.{target.component}"
            )
            plan.boundary_faces.setdefault((target.axis, target.side), {})[flat] = value
            continue
        if isinstance(target, GeometryParamTarget):
            flat = (
                target.param if target.axis is None else f"{target.param}.{target.axis}"
            )
            plan.geometry_params.setdefault(target.geometry_id, {})[flat] = value
            if target.param in ("low", "high") and target.axis is not None:
                prev = last_abs.get(key)
                plan.geometry_wall_vels.setdefault(target.geometry_id, {})[
                    target.axis
                ] = 0.0 if prev is None else (value - prev) / dt
            if target.param == "radius" and target.axis is None:
                prev = last_abs.get(key)
                plan.geometry_radius_dots[target.geometry_id] = (
                    0.0 if prev is None else (value - prev) / dt
                )

    for key, value in slot_values.items():
        target = slot_targets[key]
        if not isinstance(target, ObstaclePoseTarget) or target.kind != "center":
            continue
        vel_key = f"obstacles.{target.obstacle_id}.pose.velocity.{target.axis}"
        if vel_key in seen_keys:
            continue
        prev = last_abs.get(key)
        plan.obstacle_velocities.setdefault(target.obstacle_id, {})[target.axis] = (
            0.0 if prev is None else (value - prev) / dt
        )

    if not plan.obstacle_centers and plan.obstacle_velocities:
        plan.wall_velocities_only = dict(plan.obstacle_velocities)

    return plan


def slot_target_index(
    compiled_bindings: list[CompiledBinding],
) -> dict[str, BindingTarget]:
    """
    Index the typed targets of all compiled bindings by state key.

    Args:
        compiled_bindings: The compiled bindings of the run.

    Returns:
        The typed target of each slot, by state key.
    """
    out: dict[str, BindingTarget] = {}
    for compiled in compiled_bindings:
        out.update(compiled.slots)
    return out


def evaluate_bindings(
    compiled_bindings: list[CompiledBinding],
    tracks: dict[str, Track],
    *,
    slot_targets: dict[str, BindingTarget],
    t: float,
    accepted_step: int,
    dt: float,
    last_abs: dict[str, float],
    set_overrides: dict[str, float],
    spatial_ndim: int,
) -> tuple[dict[str, float], BindingApplyPlan]:
    """
    Evaluate the tracks into slot scalars, derive rates and build the apply plan.

    A binding whose track is disabled holds the last value of its slots. A ``set``
    override replaces the value of its key. A ``ddt`` binding differences its value
    against ``last_abs``. A binding with no track and no value, or with an unknown
    track, raises from the evaluation of its raw value.

    The function does not change ``last_abs``. The caller merges ``slot_values`` into
    it. The function adds the keys of ``set_overrides`` to ``slot_targets``.

    Args:
        compiled_bindings: The compiled bindings of the run.
        tracks: The run's tracks by name.
        slot_targets: The typed target of each slot, by state key.
        t: Time in the case's units.
        accepted_step: The accepted step number.
        dt: Time step in the case's units.
        last_abs: Slot values of the previous evaluation, by state key.
        set_overrides: Absolute values from ``set`` actions, by dotted binding path.
        spatial_ndim: Number of spatial axes of the run, 1 to 3.

    Returns:
        The evaluated scalar of each slot, by state key, and the apply plan that they
        imply.

    Raises:
        ValueError: If a ``ddt`` binding reads a vector track.
    """
    slot_values: dict[str, float] = {}

    for compiled in compiled_bindings:
        if not compiled.enabled or compiled.derive != "none":
            continue
        track = tracks.get(compiled.track) if compiled.track else None
        if track is not None and not track.enabled:
            for key in compiled.slots:
                if key in last_abs:
                    slot_values[key] = last_abs[key]
            prefix = compiled.root_target + "."
            for key, val in last_abs.items():
                if key.startswith(prefix):
                    slot_values[key] = val
            continue
        raw = compiled.raw(tracks, t=t, accepted_step=accepted_step)
        slot_values.update(compiled.values_of(raw))

    for key, val in _compile_binding_overrides(
        set_overrides, spatial_ndim=spatial_ndim
    ).items():
        if key not in slot_targets:
            slot_targets[key] = compile_binding_target(key, spatial_ndim=spatial_ndim)
        slot_values[key] = val

    for compiled in compiled_bindings:
        if not compiled.enabled or compiled.derive != "ddt":
            continue
        center_key = compiled.center_key
        if center_key is not None and center_key in slot_values:
            cur = slot_values[center_key]
            prev = last_abs.get(center_key)
            for key in compiled.slots:
                slot_values[key] = 0.0 if prev is None else (cur - prev) / dt
            continue
        raw = compiled.raw(tracks, t=t, accepted_step=accepted_step)
        if isinstance(raw, tuple):
            raise ValueError(
                f"ddt binding {compiled.root_target!r} requires a scalar track"
            )
        key = next(iter(compiled.slots))
        prev = last_abs.get(key)
        slot_values[key] = 0.0 if prev is None else (raw - prev) / dt

    plan = _build_apply_plan(
        slot_values,
        slot_targets=slot_targets,
        last_abs=last_abs,
        dt=dt,
    )
    return slot_values, plan
