# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Runtime-control and moving-obstacle resume state for simulation checkpoints.

The file holds the plain-data snapshots of the control engine and the obstacle poses. It
converts them to and from the dict that a checkpoint stores.

``neurde/simulation/lifecycle.py`` collects the state and ``run_from_config.py`` reads
it. This file is separate from ``engine.py`` because a checkpoint carries a snapshot of
plain values, never the live engine objects.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from torch import Tensor

from neurde.obstacles.pose import ObstaclePose
from neurde.runtime.control.actions import ControlAction
from neurde.utils.tensor import tensors_to_cpu

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.runtime.control.engine import RuntimeControl
    from neurde.solver.base import BaseSolver


@dataclass(frozen=True, slots=True)
class SignalRuleSnapshot:
    """
    The resume fields of one signal rule.

    Args:
        id: The rule id, which matches the snapshot to its rule.
        enabled: Whether the rule evaluates.
        hold_count: Number of satisfied samples in a row.
        prev_satisfied: Whether the rule was held at the previous sample.
        fired: Whether the rule has fired.
    """

    id: str
    enabled: bool
    hold_count: int
    prev_satisfied: bool
    fired: bool

    def to_checkpoint(self) -> dict[str, Any]:
        """
        Convert the snapshot to the dict that a checkpoint stores.

        Returns:
            The fields of the snapshot by name.
        """
        return asdict(self)

    @classmethod
    def from_checkpoint(cls, raw: Mapping[str, Any]) -> SignalRuleSnapshot:
        """
        Rebuild a snapshot from the dict that a checkpoint stores.

        Args:
            raw: The dict that :meth:`to_checkpoint` wrote.

        Returns:
            The snapshot.
        """
        return cls(**raw)


@dataclass(slots=True)
class RuntimeControlSnapshot:
    """
    The mutable resume fields of a :class:`RuntimeControl`.

    Tracks match by name, bindings by index and signals by id.

    Args:
        tracks: Enabled flag of each track, by name.
        bindings_enabled: Enabled flag of each compiled binding, by index.
        signals: The snapshot of each signal rule.
        last_abs: Slot values of the latest evaluation, by state key.
        prior_abs: Slot values before the latest evaluation, by state key.
        last_clock: Clock value of each track at the latest step, by track name.
        logged_first: Targets whose first application the log shows.
        completed_tracks: Names of the tracks whose completion the log shows.
        alarm_snapshots: Previous field of each ``rel_l2_delta`` alarm, by alarm name,
            on the CPU.
        pending_actions: Actions queued for the next step.
    """

    tracks: dict[str, bool] = field(default_factory=dict)
    bindings_enabled: list[bool] = field(default_factory=list)
    signals: list[SignalRuleSnapshot] = field(default_factory=list)
    last_abs: dict[str, float] = field(default_factory=dict)
    prior_abs: dict[str, float] = field(default_factory=dict)
    last_clock: dict[str, float] = field(default_factory=dict)
    logged_first: tuple[str, ...] = ()
    completed_tracks: tuple[str, ...] = ()
    alarm_snapshots: dict[str, Tensor] = field(default_factory=dict)
    pending_actions: list[ControlAction] = field(default_factory=list)

    @classmethod
    def from_engine(cls, control: RuntimeControl) -> RuntimeControlSnapshot:
        """
        Snapshot the resume fields of a control engine.

        Args:
            control: The engine to read.

        Returns:
            The snapshot, with the alarm snapshots moved to the CPU.
        """
        return cls(
            tracks={name: track.enabled for name, track in control.tracks.items()},
            bindings_enabled=[b.enabled for b in control.compiled_bindings],
            signals=[
                SignalRuleSnapshot(
                    id=rule.id,
                    enabled=rule.enabled,
                    hold_count=rule.hold_count,
                    prev_satisfied=rule.prev_satisfied,
                    fired=rule.fired,
                )
                for rule in control.signals
            ],
            last_abs=dict(control.last_abs),
            prior_abs=dict(control.prior_abs),
            last_clock=dict(control.last_clock),
            logged_first=tuple(sorted(control.logged_first)),
            completed_tracks=tuple(sorted(control.completed_tracks)),
            alarm_snapshots=tensors_to_cpu(control.alarm_snapshots),
            pending_actions=list(control.pending_actions),
        )

    def apply_to(self, control: RuntimeControl) -> None:
        """
        Put the snapshot back on a control engine.

        A track, binding or signal that the engine does not have is skipped. The
        engine's ``last_abs`` takes the value of ``prior_abs``. The first step of a
        resumed run repeats the evaluation that drove the next step of the stopped run.
        So its rates, such as a radius rate or the velocity of a centre, difference
        against the values before that evaluation.

        Args:
            control: The engine to restore.
        """
        for name, enabled in self.tracks.items():
            track = control.tracks.get(name)
            if track is not None:
                track.enabled = enabled
        for i, enabled in enumerate(self.bindings_enabled):
            if i >= len(control.compiled_bindings):
                break
            control.compiled_bindings[i].enabled = enabled
        by_id = {rule.id: rule for rule in control.signals}
        for snap in self.signals:
            rule = by_id.get(snap.id)
            if rule is None:
                continue
            rule.enabled = snap.enabled
            rule.hold_count = snap.hold_count
            rule.prev_satisfied = snap.prev_satisfied
            rule.fired = snap.fired
        # The first step of a resumed run is driven by repeating the evaluation that
        # drove the stopped one's next, so its rates (a radius's, a centre's velocity)
        # difference against the values before that one.
        control.last_abs = dict(self.prior_abs)
        control.prior_abs = dict(self.prior_abs)
        control.last_clock = dict(self.last_clock)
        control.logged_first = set(self.logged_first)
        control.completed_tracks = set(self.completed_tracks)
        control.alarm_snapshots = dict(self.alarm_snapshots)
        control.pending_actions = list(self.pending_actions)

    def to_checkpoint(self) -> dict[str, Any]:
        """
        Convert the snapshot to the dict that a checkpoint stores.

        Returns:
            A dict of plain values and tensors, keyed by field.
        """
        return {
            "tracks": {name: {"enabled": e} for name, e in self.tracks.items()},
            "bindings": [{"enabled": e} for e in self.bindings_enabled],
            "signals": [s.to_checkpoint() for s in self.signals],
            "last_abs": dict(self.last_abs),
            "prior_abs": dict(self.prior_abs),
            "last_clock": dict(self.last_clock),
            "logged_first": list(self.logged_first),
            "completed_tracks": list(self.completed_tracks),
            "alarm_snapshots": dict(self.alarm_snapshots),
            "pending_actions": [asdict(a) for a in self.pending_actions],
        }

    @classmethod
    def from_checkpoint(cls, raw: Mapping[str, Any]) -> RuntimeControlSnapshot:
        """
        Rebuild a snapshot from the dict that a checkpoint stores.

        Args:
            raw: The dict that :meth:`to_checkpoint` wrote.

        Returns:
            The snapshot.
        """
        return cls(
            tracks={name: spec["enabled"] for name, spec in raw["tracks"].items()},
            bindings_enabled=[spec["enabled"] for spec in raw["bindings"]],
            signals=[SignalRuleSnapshot.from_checkpoint(s) for s in raw["signals"]],
            last_abs=dict(raw["last_abs"]),
            prior_abs=dict(raw["prior_abs"]),
            last_clock=dict(raw["last_clock"]),
            logged_first=tuple(raw["logged_first"]),
            completed_tracks=tuple(raw["completed_tracks"]),
            alarm_snapshots=dict(raw["alarm_snapshots"]),
            pending_actions=[ControlAction(**a) for a in raw["pending_actions"]],
        )


@dataclass(slots=True)
class RuntimeResumeState:
    """
    The resume slice for runtime control and obstacle poses.

    The live engine objects stay on the solver. This slice is what the checkpoint
    carries, so a resumed run picks up the tracks, signals and poses where it stopped.

    Args:
        obstacle_poses: Pose of each obstacle, by ``control_id``.
        runtime_control: The control snapshot, or ``None`` for a run without control.
        step_offset: Offset that the solver adds to its step counter to get the
            accepted step number of runtime control.
    """

    obstacle_poses: dict[str, ObstaclePose] = field(default_factory=dict)
    runtime_control: RuntimeControlSnapshot | None = None
    step_offset: int = 0

    @classmethod
    def collect_from_solver(cls, solver: BaseSolver) -> RuntimeResumeState | None:
        """
        Collect the resume state of a solver.

        A solver with no runtime control gives ``None``, even if it has obstacles.
        Only runtime control moves an obstacle, so such a run keeps its authored poses.

        Args:
            solver: The solver to read.

        Returns:
            The state, or ``None`` if the solver has no runtime control.
        """
        runtime_control = solver.runtime_control
        if runtime_control is None:
            return None
        obstacles = solver.obstacles
        return cls(
            obstacle_poses={} if obstacles is None else obstacles.poses(),
            runtime_control=RuntimeControlSnapshot.from_engine(runtime_control),
            step_offset=solver.runtime_control_step_offset,
        )

    def apply_to_solver(self, solver: BaseSolver, fields: Fields) -> None:
        """
        Put the poses and the control state of a resumed run back.

        The carrier is needed because a restored pose remasks the grid, and the masks
        live on it.

        Args:
            solver: The solver to restore.
            fields: The carrier that holds the obstacle masks.
        """
        if solver.obstacles is not None:
            solver.obstacles.restore(fields, self.obstacle_poses)
        if solver.runtime_control is not None and self.runtime_control is not None:
            self.runtime_control.apply_to(solver.runtime_control)
        solver.runtime_control_step_offset = self.step_offset

    def to_checkpoint(self) -> dict[str, Any]:
        """
        Convert the state to the dict that a checkpoint stores.

        Returns:
            The obstacle poses, the step offset and, if present, the control snapshot.
        """
        out: dict[str, Any] = {
            "obstacle_poses": {
                k: v.to_checkpoint() for k, v in self.obstacle_poses.items()
            },
            "step_offset": self.step_offset,
        }
        if self.runtime_control is not None:
            out["runtime_control"] = self.runtime_control.to_checkpoint()
        return out

    @classmethod
    def from_checkpoint(
        cls, raw: Mapping[str, Any] | None
    ) -> RuntimeResumeState | None:
        """
        Rebuild the state that the ``runtime`` slice of a checkpoint carries.

        Args:
            raw: The ``runtime`` slice, or ``None``.

        Returns:
            The state, or ``None`` when the slice is missing or empty.
        """
        if not raw:
            return None
        control = raw.get("runtime_control")
        return cls(
            obstacle_poses={
                key: ObstaclePose.from_checkpoint(entry)
                for key, entry in raw["obstacle_poses"].items()
            },
            runtime_control=(
                None
                if control is None
                else RuntimeControlSnapshot.from_checkpoint(control)
            ),
            step_offset=raw["step_offset"],
        )


__all__ = [
    "RuntimeControlSnapshot",
    "RuntimeResumeState",
    "SignalRuleSnapshot",
]
