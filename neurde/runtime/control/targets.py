# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Typed binding targets and the functions that parse a dotted binding path into them.

A target says which thing a binding drives: an obstacle pose, a geometry parameter, a
forcing knob or a domain face. The parse runs at config load, never during a step.

``compiled.py``, ``consumers.py``, ``driven.py``, ``obstacle_speed.py`` and
``engine.py`` import the target types. This file is separate from ``compiled.py``
because ``driven.py`` and ``obstacle_speed.py`` need the targets before any solver
exists, and they do not need the evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from neurde.config.common.boundary_conditions import FACE_SIDES, FaceSide
from neurde.config.components.drivers import SOURCE_PARAMS, SOURCES_PREFIX
from neurde.runtime.control.bindings import split_path
from neurde.utils.layout import SPATIAL_AXIS_NAMES

PoseKind = Literal["center", "velocity"]

# Face quantities that carry a direction, and so expand to one slot per axis.
VECTOR_FACE_PARAMS: frozenset[str] = frozenset({"velocity"})


def _require_component_axis(label: str, spatial_ndim: int) -> int:
    """Return the axis index of a binding component, or raise a ``ValueError``."""
    if label not in SPATIAL_AXIS_NAMES:
        raise ValueError(
            f"unknown component {label!r}; use one of {list(SPATIAL_AXIS_NAMES)}"
        )
    idx = SPATIAL_AXIS_NAMES.index(label)
    if idx >= spatial_ndim:
        raise ValueError(f"component {label!r} exceeds spatial dims {spatial_ndim}")
    return idx


def _expanded_component_paths(prefix: str, *, spatial_ndim: int) -> list[str]:
    """``prefix.x``, … for the active spatial dimensionality."""
    if spatial_ndim < 1 or spatial_ndim > len(SPATIAL_AXIS_NAMES):
        raise ValueError(
            f"spatial_ndim must be in 1..{len(SPATIAL_AXIS_NAMES)}; got {spatial_ndim}"
        )
    return [f"{prefix}.{name}" for name in SPATIAL_AXIS_NAMES[:spatial_ndim]]


@dataclass(frozen=True, slots=True)
class ObstaclePoseTarget:
    """
    The target ``obstacles.<id>.pose.center|velocity.<axis>``.

    Args:
        obstacle_id: The ``control_id`` of the obstacle.
        kind: ``center`` or ``velocity``.
        axis: Axis name: ``x``, ``y`` or ``z``.
    """

    obstacle_id: str
    kind: PoseKind
    axis: str


@dataclass(frozen=True, slots=True)
class GeometryParamTarget:
    """
    The target ``geometry.<id>.params.<param>[.<axis>]``.

    Args:
        geometry_id: The id of the geometry.
        param: The parameter name, such as ``radius``, ``length``, ``low`` or ``high``.
        axis: Axis name of a vector parameter, or ``None`` for a scalar.
    """

    geometry_id: str
    param: str
    axis: str | None


# ``position`` is the one vector a multipole source is driven on, so it takes an axis.
# The other drivable names (`SOURCE_PARAMS`) are scalars.
SOURCE_VECTOR_PARAMS: frozenset[str] = frozenset({"position"})


@dataclass(frozen=True, slots=True)
class ForcingParamTarget:
    """
    The target of a knob of the configured forcing law.

    ``forcing.params.<param>`` is a knob of the law as a whole.
    ``forcing.params.sources.<id>.<param>[.<axis>]`` is a knob of one multipole source,
    named by the ``control_id`` that the source declares.

    Args:
        param: The knob name.
        source: The ``control_id`` of the source, or ``None`` for a knob of the law.
        axis: Axis name of a vector knob, or ``None`` for a scalar.
    """

    param: str
    source: str | None = None
    axis: str | None = None

    @property
    def key(self) -> str:
        """The flat recorded name, such as ``rate`` or ``src_position_x``."""
        return "_".join(p for p in (self.source, self.param, self.axis) if p)


@dataclass(frozen=True, slots=True)
class BoundaryFaceTarget:
    """
    The target ``boundary.<x|y|z>.<low|high>.<param>[.<x|y|z>]``, one domain face.

    Args:
        axis: Axis name of the face: ``x``, ``y`` or ``z``.
        side: ``low`` or ``high``.
        param: The face quantity, such as ``velocity``.
        component: Axis name of a vector quantity, or ``None`` for a scalar.
    """

    axis: str
    side: FaceSide
    param: str
    component: str | None


BindingTarget = (
    ObstaclePoseTarget | GeometryParamTarget | ForcingParamTarget | BoundaryFaceTarget
)


def _compile_source_target(
    path: str, parts: list[str], *, spatial_ndim: int
) -> ForcingParamTarget:
    """``forcing.params.sources.<id>.<param>[.<axis>]``."""
    source, param = parts[3], parts[4]
    axis = parts[5] if len(parts) == 6 else None
    if param not in SOURCE_PARAMS:
        raise ValueError(
            f"a source cannot be driven on {param!r} in {path!r}; use one of "
            f"{sorted(SOURCE_PARAMS)}"
        )
    if param in SOURCE_VECTOR_PARAMS and axis is None:
        raise ValueError(f"{param} is a vector; {path!r} needs a .x/.y/.z component")
    if param not in SOURCE_VECTOR_PARAMS and axis is not None:
        raise ValueError(f"{param} is scalar; omit the component in {path!r}")
    if axis is not None:
        _require_component_axis(axis, spatial_ndim)
    return ForcingParamTarget(param=param, source=source, axis=axis)


def compile_binding_target(path: str, *, spatial_ndim: int) -> BindingTarget:
    """
    Parse one fully qualified dotted binding path into its typed target.

    Args:
        path: The dotted path, such as ``obstacles.<id>.pose.center.x``.
        spatial_ndim: Number of spatial axes of the run, 1 to 3.

    Returns:
        The typed target.

    Raises:
        ValueError: If the path is empty, names an unsupported target, or misuses a
            component.
    """
    parts = split_path(path)
    if not parts:
        raise ValueError("empty binding target")
    if parts[0] == "obstacles":
        if (
            len(parts) < 4
            or parts[2] != "pose"
            or parts[3] not in ("center", "velocity")
        ):
            raise ValueError(
                f"unsupported obstacles binding {path!r}; use "
                "obstacles.<id>.pose.center|velocity[.<x|y|z>]"
            )
        kind: PoseKind = parts[3]  # type: ignore[assignment]
        axis = parts[4] if len(parts) >= 5 else "x"
        _require_component_axis(axis, spatial_ndim)
        return ObstaclePoseTarget(obstacle_id=parts[1], kind=kind, axis=axis)

    if parts[0] == "geometry":
        if len(parts) < 4 or parts[2] != "params":
            raise ValueError(
                f"unsupported geometry binding {path!r}; use "
                "geometry.<id>.params.<name>[.<x|y|z>]"
            )
        param = parts[3]
        axis = parts[4] if len(parts) >= 5 else None
        if param in ("radius", "length") and axis is not None:
            raise ValueError(f"{param} is scalar; omit component in {path!r}")
        if param in ("low", "high") and axis is None:
            raise ValueError(f"geometry {path!r} requires .x/.y/.z for params.{param}")
        if axis is not None:
            _require_component_axis(axis, spatial_ndim)
        return GeometryParamTarget(geometry_id=parts[1], param=param, axis=axis)

    if parts[0] == "forcing":
        if len(parts) == 3 and parts[1] == "params":
            return ForcingParamTarget(param=parts[2])
        if tuple(parts[:3]) == SOURCES_PREFIX and len(parts) in (5, 6):
            return _compile_source_target(path, parts, spatial_ndim=spatial_ndim)
        raise ValueError(
            f"unsupported forcing binding {path!r}; use forcing.params.<name> or "
            "forcing.params.sources.<id>.<gain|angle|position>[.<x|y|z>]"
        )

    if parts[0] == "boundary":
        if len(parts) < 4:
            raise ValueError(
                f"unsupported boundary binding {path!r}; use "
                "boundary.<x|y|z>.<low|high>.<param>[.<x|y|z>]"
            )
        axis = parts[1]
        _require_component_axis(axis, spatial_ndim)
        side = parts[2]
        if side not in FACE_SIDES:
            raise ValueError(
                f"unknown face side {side!r} in {path!r}; use one of {list(FACE_SIDES)}"
            )
        param = parts[3]
        component = parts[4] if len(parts) >= 5 else None
        if component is None and param in VECTOR_FACE_PARAMS:
            raise ValueError(
                f"{param} is a vector; {path!r} needs a .x/.y/.z component"
            )
        if component is not None:
            if param not in VECTOR_FACE_PARAMS:
                raise ValueError(f"{param} is scalar; omit the component in {path!r}")
            _require_component_axis(component, spatial_ndim)
        return BoundaryFaceTarget(
            axis=axis,
            side=side,  # type: ignore[arg-type]
            param=param,
            component=component,
        )

    raise ValueError(
        f"unsupported binding target {path!r}; use "
        "obstacles.*.pose.center|velocity, geometry.*.params.*, forcing.params.*, "
        "or boundary.<axis>.<side>.*"
    )


def _vector_expand_slot_paths(root: str, *, spatial_ndim: int) -> list[str]:
    """The state keys of a binding root: one per axis for a vector, else the root."""
    parts = split_path(root)
    if not parts:
        raise ValueError("empty binding target")
    last = parts[-1]
    if last in SPATIAL_AXIS_NAMES:
        return [root]
    if last in ("center", "velocity") and len(parts) >= 2 and parts[-2] == "pose":
        return _expanded_component_paths(root, spatial_ndim=spatial_ndim)
    if last in ("low", "high") and len(parts) >= 2 and parts[-2] == "params":
        return _expanded_component_paths(root, spatial_ndim=spatial_ndim)
    if parts[0] == "boundary" and last in VECTOR_FACE_PARAMS:
        return _expanded_component_paths(root, spatial_ndim=spatial_ndim)
    if tuple(parts[:3]) == SOURCES_PREFIX and last in SOURCE_VECTOR_PARAMS:
        return _expanded_component_paths(root, spatial_ndim=spatial_ndim)
    return [root]


def compile_binding_slots(
    root: str, *, spatial_ndim: int
) -> tuple[tuple[str, BindingTarget], ...]:
    """
    Expand an authored ``target`` into ``(state_key, typed target)`` slots.

    A vector root expands into one slot for each spatial axis. A scalar root gives one
    slot.

    Args:
        root: The authored dotted target.
        spatial_ndim: Number of spatial axes of the run, 1 to 3.

    Returns:
        The state key and the typed target of each slot.
    """
    keys = _vector_expand_slot_paths(root, spatial_ndim=spatial_ndim)
    return tuple(
        (key, compile_binding_target(key, spatial_ndim=spatial_ndim)) for key in keys
    )
