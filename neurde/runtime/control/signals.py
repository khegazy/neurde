# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Signal rules that turn an alarm threshold into the control actions they fire.

:class:`SignalRule` evaluates one ``when`` alarm threshold with hold, edge and once
semantics. It returns the :class:`ControlAction` list that it fires.

This file is separate from ``engine.py``, its only importer. The engine is already
large, and the rule state machine stays apart from the track, binding and alarm wiring.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from neurde.config.components.runtime_control import CompareOp, EdgeMode, SignalConfig
from neurde.runtime.control.actions import ControlAction, parse_do_actions
from neurde.runtime.control.monitors import Alarm


def _compare(op: CompareOp, left: float, right: float) -> bool:
    if op == "<":
        return left < right
    if op == "<=":
        return left <= right
    if op == ">":
        return left > right
    if op == ">=":
        return left >= right
    if op == "==":
        return left == right
    if op == "!=":
        return left != right
    raise ValueError(f"unknown compare op {op!r}")


@dataclass
class SignalRule:
    """
    One ``when`` and ``do`` rule with hold, edge and once semantics.

    A sample satisfies the rule when ``value op threshold`` holds. The rule is held
    after ``hold`` satisfied samples in a row. The ``edge`` decides when a held state
    fires: ``rising`` fires when the rule becomes held, ``falling`` fires when it stops
    being held, and ``level`` fires at every sample while it is held.

    Args:
        id: The rule name, used in log lines and checkpoints.
        alarm: Name of the alarm that supplies the samples.
        op: The comparison between a sample and the threshold.
        threshold: The value that a sample is compared with, in the units of the alarm.
        actions: The actions that the rule fires.
        hold: Number of satisfied samples in a row that make the rule held. A value
            below 1 counts as 1.
        edge: ``rising``, ``falling`` or ``level``.
        once: If true, the rule fires at most once.
        enabled: Whether the rule evaluates.
        hold_count: Number of satisfied samples in a row so far.
        prev_satisfied: Whether the rule was held at the previous sample.
        fired: Whether the rule has fired.
    """

    id: str
    alarm: str
    op: CompareOp
    threshold: float
    actions: list[ControlAction]
    hold: int = 1
    edge: EdgeMode = "rising"
    once: bool = True
    enabled: bool = True
    hold_count: int = field(default=0, repr=False)
    prev_satisfied: bool = field(default=False, repr=False)
    fired: bool = field(default=False, repr=False)

    def update(self, value: float | None) -> list[ControlAction]:
        """
        Ingest one alarm sample.

        A ``None`` sample means no check this step, because of the cadence or the first
        delta. The hold state stays unchanged. A disabled rule, and a rule with ``once``
        that has fired, ignore the sample. An unknown comparison operator raises a
        ``ValueError``.

        Args:
            value: The alarm sample, or ``None`` when the alarm made no check.

        Returns:
            The actions that fire at this sample. The list is empty if none fire.

        Raises:
            ValueError: If ``edge`` is not a known edge mode.
        """
        if not self.enabled or (self.once and self.fired):
            return []
        if value is None:
            return []

        satisfied = _compare(self.op, value, self.threshold)
        if satisfied:
            self.hold_count += 1
        else:
            self.hold_count = 0

        held = self.hold_count >= max(1, self.hold)
        fire = False
        if self.edge == "level":
            fire = held
        elif self.edge == "rising":
            fire = held and not self.prev_satisfied
        elif self.edge == "falling":
            fire = (not held) and self.prev_satisfied
        else:
            raise ValueError(f"unknown edge mode {self.edge!r}")

        self.prev_satisfied = held
        if not fire:
            return []
        self.fired = True
        return list(self.actions)


def build_signal(cfg: SignalConfig, *, index: int) -> SignalRule:
    """
    Build the rule that a validated ``signals`` entry states.

    The rule id defaults to ``signal_<index>``.

    Args:
        cfg: The validated ``signals`` entry.
        index: Position of the entry in the ``signals`` list.

    Returns:
        The rule.

    Raises:
        ValueError: If the entry has an empty ``do``.
    """
    sid = cfg.id if cfg.id is not None else f"signal_{index}"
    actions = parse_do_actions(cfg.do)
    if not actions:
        raise ValueError(f"signal {sid!r} requires non-empty do")
    return SignalRule(
        id=sid,
        alarm=cfg.when.alarm,
        op=cfg.when.op,
        threshold=cfg.when.value,
        actions=actions,
        hold=cfg.when.hold,
        edge=cfg.edge,
        once=cfg.once,
        enabled=cfg.enabled,
    )


def evaluate_signals(
    signals: list[SignalRule],
    alarms: dict[str, Alarm],
    alarm_values: dict[str, float | None],
) -> list[tuple[SignalRule, list[ControlAction]]]:
    """
    Update all enabled signals from the alarm samples of this step.

    Args:
        signals: The signal rules.
        alarms: The alarms by name, which every enabled rule must reference.
        alarm_values: The sample of each alarm by name. ``None`` means no check this
            step.

    Returns:
        A ``(rule, actions)`` pair for each rule that fires this step.

    Raises:
        KeyError: If an enabled rule references an alarm that does not exist.
    """
    fired: list[tuple[SignalRule, list[ControlAction]]] = []
    for rule in signals:
        if not rule.enabled:
            continue
        if rule.alarm not in alarms:
            raise KeyError(
                f"signal {rule.id!r} references unknown alarm {rule.alarm!r}"
            )
        actions = rule.update(alarm_values.get(rule.alarm))
        if actions:
            fired.append((rule, actions))
    return fired
