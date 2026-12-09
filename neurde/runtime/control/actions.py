# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Discrete runtime-control actions and the ``[control]`` console log lines.

Signals, editor controls and future hooks change solver state only by queueing
:class:`ControlAction` values or by calling :func:`apply_control_actions`. Continuous
track bindings run in :meth:`RuntimeControl.step` and share the log helper for edge
events.

This file is separate from ``engine.py`` because ``signals.py`` and ``resume.py`` import
the action type and ``engine.py`` imports both of them. A merge would make the imports
circular.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from neurde.logging.stdio import NeurdeProcessLog
    from neurde.runtime.control.engine import RuntimeControl
    from neurde.solver.base import BaseSolver

ActionKind = Literal[
    "set",
    "start_track",
    "stop_track",
    "stop",
    "checkpoint",
]


def parse_action_kind(value: str) -> ActionKind:
    """
    Check a string against the action kinds and return it.

    Args:
        value: The authored kind name.

    Returns:
        ``value``, typed as an :data:`ActionKind`.

    Raises:
        ValueError: If ``value`` is not one of the action kinds.
    """
    match value:
        case "set" | "start_track" | "stop_track" | "stop" | "checkpoint":
            return value
    raise ValueError(f"unknown control action kind {value!r}")


CONTROL_LOG_PREFIX = "[control] "


@dataclass(frozen=True)
class ControlAction:
    """
    One discrete control mutation.

    ``kind`` selects which fields are required:

    * ``set``: ``target`` and ``value``. The value is an absolute override for this
      step.
    * ``start_track`` and ``stop_track``: ``track``.
    * ``stop``: an optional ``reason``. The default is ``signal:control_stop``.
    * ``checkpoint``: an optional ``name`` label. The default is ``control``.

    Args:
        kind: The action to run.
        target: Dotted binding path that a ``set`` action overrides.
        value: Absolute value of a ``set`` action, in the case's units.
        track: Name of the track that a ``start_track`` or ``stop_track`` action
            switches.
        reason: Stop reason that a ``stop`` action records.
        name: Label of the checkpoint that a ``checkpoint`` action requests.
    """

    kind: ActionKind
    target: str | None = None
    value: float | None = None
    track: str | None = None
    reason: str | None = None
    name: str | None = None


def format_control_value(value: float) -> str:
    """
    Format a scalar for a control log line.

    Args:
        value: The number to print.

    Returns:
        The value with at most six significant digits.
    """
    return f"{value:.6g}"


def log_control(
    logger: NeurdeProcessLog,
    *,
    accepted_step: int,
    t: float,
    detail: str,
) -> None:
    """
    Emit one ``[control]`` log line.

    The line carries the accepted step, the time and a detail text. A ``None`` logger
    logs nothing.

    Args:
        logger: The solver's process logger.
        accepted_step: The accepted step number.
        t: Time in the case's units.
        detail: The text after the step and the time.
    """
    if logger is None:
        return
    logger.info(
        "%sstep=%s t=%.6g %s",
        CONTROL_LOG_PREFIX,
        accepted_step,
        t,
        detail,
    )


def log_unfired_signals(
    control: RuntimeControl,
    solver: BaseSolver,
    *,
    accepted_step: int,
    t: float,
) -> list[str]:
    """
    Log the enabled signals that never fired during the run.

    Args:
        control: The run's runtime control.
        solver: The solver that owns the logger.
        accepted_step: The accepted step number to print.
        t: Time in the case's units.

    Returns:
        The ids of the unfired signals. The list is empty if every enabled signal fired.
    """
    unfired = [rule for rule in control.signals if rule.enabled and not rule.fired]
    if not unfired:
        return []
    logger = solver.logger
    ids = [rule.id for rule in unfired]
    detail_parts = [
        f"{rule.id}(hold={rule.hold_count}/{rule.hold}, alarm={rule.alarm})"
        for rule in unfired
    ]
    log_control(
        logger,
        accepted_step=accepted_step,
        t=t,
        detail="signals never fired: " + ", ".join(detail_parts),
    )
    return ids


def apply_control_actions(
    control: RuntimeControl,
    solver: BaseSolver,
    actions: Sequence[ControlAction],
    *,
    t: float,
    accepted_step: int,
) -> dict[str, float]:
    """
    Run discrete actions against the control state and the solver, and log each one.

    A ``stop`` action also sets ``solver.control_stop_reason``. A ``checkpoint``
    action sets ``solver.control_checkpoint_request``.

    Args:
        control: The run's runtime control, whose tracks the actions switch.
        solver: The solver that the actions mutate.
        actions: The actions to run, in order.
        t: Time in the case's units.
        accepted_step: The accepted step number.

    Returns:
        The absolute values of the ``set`` actions, keyed by dotted binding path. The
        next binding evaluation merges them in.

    Raises:
        ValueError: If an action lacks a required field or has an unknown kind.
        KeyError: If a track action names a track that does not exist.
    """
    set_overrides: dict[str, float] = {}
    stop_reason: str | None = None
    if not actions:
        return set_overrides
    logger = solver.logger

    for action in actions:
        kind = action.kind
        if kind == "start_track":
            name = action.track
            if not name:
                raise ValueError("start_track action requires track")
            track = control.tracks.get(name)
            if track is None:
                raise KeyError(f"start_track references unknown track {name!r}")
            was = track.enabled
            track.enabled = True
            if not was:
                log_control(
                    logger,
                    accepted_step=accepted_step,
                    t=t,
                    detail=f"start_track={name}",
                )
            else:
                log_control(
                    logger,
                    accepted_step=accepted_step,
                    t=t,
                    detail=f"start_track={name} (already enabled)",
                )
            continue

        if kind == "stop_track":
            name = action.track
            if not name:
                raise ValueError("stop_track action requires track")
            track = control.tracks.get(name)
            if track is None:
                raise KeyError(f"stop_track references unknown track {name!r}")
            was = track.enabled
            track.enabled = False
            if was:
                log_control(
                    logger,
                    accepted_step=accepted_step,
                    t=t,
                    detail=f"stop_track={name}",
                )
            else:
                log_control(
                    logger,
                    accepted_step=accepted_step,
                    t=t,
                    detail=f"stop_track={name} (already stopped)",
                )
            continue

        if kind == "stop":
            reason = action.reason or "signal:control_stop"
            stop_reason = reason
            log_control(
                logger,
                accepted_step=accepted_step,
                t=t,
                detail=f"stop reason={reason}",
            )
            continue

        if kind == "set":
            if not action.target or action.value is None:
                raise ValueError("set action requires target and value")
            set_overrides[action.target] = action.value
            log_control(
                logger,
                accepted_step=accepted_step,
                t=t,
                detail=(f"set {action.target}={format_control_value(action.value)}"),
            )
            continue

        if kind == "checkpoint":
            label = action.name or "control"
            setattr(solver, "control_checkpoint_request", label)
            log_control(
                logger,
                accepted_step=accepted_step,
                t=t,
                detail=f"checkpoint name={label}",
            )
            continue

        raise ValueError(f"unknown control action kind {kind!r}")

    if stop_reason is not None:
        solver.control_stop_reason = stop_reason
    return set_overrides


def parse_do_actions(raw: object) -> list[ControlAction]:
    """
    Normalize the authored ``do`` entry into a list of :class:`ControlAction`.

    The entry is a single mapping or a list of mappings. These forms are valid::

        {start_track: name}
        {stop_track: name}
        {stop: reason_or_true}
        {set: {target: path, value: 1.0}}
        {checkpoint: label}
        {kind: set, target: ..., value: ...}   # explicit

    Args:
        raw: The ``do`` value of a signal, or ``None``.

    Returns:
        One action for each entry. The list is empty if ``raw`` is ``None``.

    Raises:
        TypeError: If ``raw`` or an entry is not a mapping or list, or ``set`` is not a
            mapping.
        ValueError: If an entry has no known key.
    """
    if raw is None:
        return []
    items: Sequence[Any]
    if isinstance(raw, dict):
        items = [raw]
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        raise TypeError(f"do must be a mapping or list; got {type(raw)!r}")

    out: list[ControlAction] = []
    for item in items:
        if not isinstance(item, dict):
            raise TypeError(f"do entry must be a mapping; got {type(item)!r}")
        if "kind" in item:
            out.append(
                ControlAction(
                    kind=parse_action_kind(item["kind"]),
                    target=None if item.get("target") is None else str(item["target"]),
                    value=(None if item.get("value") is None else float(item["value"])),
                    track=None if item.get("track") is None else str(item["track"]),
                    reason=None if item.get("reason") is None else str(item["reason"]),
                    name=None if item.get("name") is None else str(item["name"]),
                )
            )
            continue
        if "start_track" in item:
            out.append(
                ControlAction(kind="start_track", track=str(item["start_track"]))
            )
            continue
        if "stop_track" in item:
            out.append(ControlAction(kind="stop_track", track=str(item["stop_track"])))
            continue
        if "stop" in item:
            reason = item["stop"]
            if reason is True or reason is None:
                reason = "signal:control_stop"
            out.append(ControlAction(kind="stop", reason=str(reason)))
            continue
        if "set" in item:
            spec = item["set"]
            if not isinstance(spec, dict):
                raise TypeError("do.set must be {target, value}")
            out.append(
                ControlAction(
                    kind="set",
                    target=str(spec["target"]),
                    value=float(spec["value"]),
                )
            )
            continue
        if "checkpoint" in item:
            out.append(ControlAction(kind="checkpoint", name=str(item["checkpoint"])))
            continue
        raise ValueError(
            "unknown do entry keys "
            f"{sorted(item)!r}; use {[f'{x}/' for x in ActionKind]}"
        )
    return out
