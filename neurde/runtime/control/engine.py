# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The runtime control engine that steps tracks, bindings, alarms and signals.

:class:`RuntimeControl` holds the tracks, the compiled bindings, the alarms and the
signal rules of a run. It steps them after each accepted step.

``solver.py`` builds one :class:`RuntimeControl` from the case. This file is the one
place that wires the parts together. Each part stays in its own file, so none of them
imports the solver state it does not use.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from torch import Tensor

from neurde.config.components.runtime_control import RuntimeControlConfig
from neurde.config.tracks import (
    Track,
    TrackKind,
    build_tracks,
    library_kinds,
    track_clock,
)
from neurde.fields import Fields
from neurde.runtime.control.actions import (
    ControlAction,
    apply_control_actions,
    format_control_value,
    log_control,
    log_unfired_signals,
)
from neurde.runtime.control.apply_plan import apply_binding_plan
from neurde.runtime.control.compiled import (
    CompiledBinding,
    compile_binding,
    evaluate_bindings,
    slot_target_index,
)
from neurde.runtime.control.dd import sync_control_stop_reason
from neurde.runtime.control.monitors import Alarm, build_alarm, evaluate_alarm
from neurde.runtime.control.regions import AlarmRegion, build_alarm_region
from neurde.runtime.control.signals import SignalRule, build_signal, evaluate_signals
from neurde.runtime.control.targets import BindingTarget

if TYPE_CHECKING:
    from neurde.solver.base import BaseSolver


@dataclass
class RuntimeControl:
    """
    The eager post-accept control spine of a run.

    Tracks and bindings drive values at every step. Alarms and signals produce discrete
    :class:`ControlAction` values. The signals run **after** the binding consumers, so
    the trip step is a normal physics update. Fired actions apply at once. For example,
    ``stop`` sets ``control_stop_reason``. An action queued with :meth:`request` applies
    at the start of the next step.

    Args:
        tracks: The run's tracks, by name.
        compiled_bindings: The bindings compiled to typed slots.
        slot_targets: The typed target of each slot, by state key.
        alarm_regions: The alarm regions, by name.
        alarms: The alarms, by name.
        signals: The signal rules, in the order the case authors them.
        last_abs: Slot values of the latest evaluation, by state key.
        prior_abs: What ``last_abs`` was before the latest evaluation. A repeat of that
            evaluation differences its rates against these values. A resume repeats the
            evaluation that drove its first step.
        last_applied_step: The step for which the bindings were last applied, or
            ``None``. A second application for the same step is a repeat. It differences
            its rates against ``prior_abs``, as the first did, and not against the
            values the first left.
        last_clock: Clock value of each track at the latest step, by track name.
        pending_actions: Actions queued by :meth:`request` for the next step.
        logged_first: Targets whose first application the log already shows.
        completed_tracks: Names of the tracks whose completion the log already shows.
        alarm_snapshots: The previous field of each ``rel_l2_delta`` alarm, by alarm
            name.
        spatial_ndim: Number of spatial axes of the run, 1 to 3.
    """

    tracks: dict[str, Track] = field(default_factory=dict)
    compiled_bindings: list[CompiledBinding] = field(default_factory=list)
    slot_targets: dict[str, BindingTarget] = field(default_factory=dict)
    alarm_regions: dict[str, AlarmRegion] = field(default_factory=dict)
    alarms: dict[str, Alarm] = field(default_factory=dict)
    signals: list[SignalRule] = field(default_factory=list)
    last_abs: dict[str, float] = field(default_factory=dict)
    prior_abs: dict[str, float] = field(default_factory=dict)
    last_applied_step: int | None = None
    last_clock: dict[str, float] = field(default_factory=dict)
    pending_actions: list[ControlAction] = field(default_factory=list)
    logged_first: set[str] = field(default_factory=set)
    completed_tracks: set[str] = field(default_factory=set)
    alarm_snapshots: dict[str, Tensor] = field(default_factory=dict)
    spatial_ndim: int = 3

    @classmethod
    def from_config(
        cls,
        cfg: RuntimeControlConfig | None,
        *,
        spatial_ndim: int = 3,
        track_kinds: Mapping[str, TrackKind] | None = None,
    ) -> RuntimeControl | None:
        """
        Build the control from its authored config.

        ``track_kinds`` are the track types in scope. The default is the library's
        types. For a run with group tracks it is what ``resolve_track_kinds`` found for
        the case.

        Args:
            cfg: The authored ``runtime_control`` block, or ``None``.
            spatial_ndim: Number of spatial axes of the run, 1 to 3.
            track_kinds: The track types in scope, by name. ``None`` selects the
                library's types.

        Returns:
            The control, or ``None`` when ``cfg`` is ``None`` or has no tracks,
            bindings, alarm regions, alarms or signals.

        Raises:
            KeyError: If a signal names an alarm that does not exist.
        """
        if cfg is None:
            return None
        parsed = cfg
        if (
            not parsed.tracks
            and not parsed.bindings
            and not parsed.alarm_regions
            and not parsed.alarms
            and not parsed.signals
        ):
            return None

        tracks = build_tracks(
            parsed, library_kinds() if track_kinds is None else track_kinds
        )
        compiled_bindings = [
            compile_binding(spec, spatial_ndim=spatial_ndim) for spec in parsed.bindings
        ]
        slot_targets = slot_target_index(compiled_bindings)
        alarm_regions = {
            name: build_alarm_region(name, spec)
            for name, spec in parsed.alarm_regions.items()
        }
        alarms = {
            name: build_alarm(name, spec, regions=alarm_regions)
            for name, spec in parsed.alarms.items()
        }
        signals = [build_signal(spec, index=i) for i, spec in enumerate(parsed.signals)]
        for rule in signals:
            if rule.alarm not in alarms:
                raise KeyError(
                    f"signal {rule.id!r} references unknown alarm {rule.alarm!r}"
                )
        return cls(
            tracks=tracks,
            compiled_bindings=compiled_bindings,
            slot_targets=slot_targets,
            alarm_regions=alarm_regions,
            alarms=alarms,
            signals=signals,
            spatial_ndim=spatial_ndim,
        )

    def request(self, action: ControlAction) -> None:
        """
        Queue a discrete action for the next step.

        The next call of :meth:`step` applies the action. An action queued during a step
        waits for the step after it.

        Args:
            action: The action to queue.
        """
        self.pending_actions.append(action)

    def log_unfired_signals(
        self, solver: BaseSolver, *, accepted_step: int, t: float
    ) -> list[str]:
        """
        Emit ``[control]`` lines for the enabled signals that never fired.

        Args:
            solver: The solver that owns the logger.
            accepted_step: The accepted step number to print.
            t: Time in the case's units.

        Returns:
            The ids of the unfired signals.
        """
        return log_unfired_signals(self, solver, accepted_step=accepted_step, t=t)

    def _log_binding_edges(
        self,
        solver: BaseSolver,
        slot_values: dict[str, float],
        *,
        t: float,
        accepted_step: int,
    ) -> None:
        """Log first apply and linear-track completion (not every continuous set)."""
        logger = solver.logger
        target_to_track: dict[str, str] = {}
        for binding in self.compiled_bindings:
            if binding.enabled and binding.track and binding.derive == "none":
                target_to_track[binding.root_target] = binding.track

        for target, value in slot_values.items():
            if ".pose.velocity." in target:
                continue
            if target not in self.logged_first:
                self.logged_first.add(target)
                log_control(
                    logger,
                    accepted_step=accepted_step,
                    t=t,
                    detail=(f"set {target}={format_control_value(value)} (first)"),
                )

            track_name = target_to_track.get(target)
            if track_name is None:
                for bind_tgt, tn in target_to_track.items():
                    if target.startswith(bind_tgt + "."):
                        track_name = tn
                        break
            if track_name is None or track_name in self.completed_tracks:
                continue
            track = self.tracks.get(track_name)
            if track is None or track.ends_at is None:
                continue
            clock = track_clock(track, t=t, accepted_step=accepted_step)
            prev_clock = self.last_clock.get(track_name)
            if prev_clock is not None and prev_clock < track.ends_at <= clock:
                self.completed_tracks.add(track_name)
                log_control(
                    logger,
                    accepted_step=accepted_step,
                    t=t,
                    detail=(
                        f"track {track_name} completed "
                        f"({target}={format_control_value(value)})"
                    ),
                )

        for name, track in self.tracks.items():
            self.last_clock[name] = track_clock(track, t=t, accepted_step=accepted_step)

    def _run_signals(
        self,
        solver: BaseSolver,
        fields: Fields | None,
        *,
        t: float,
        accepted_step: int,
    ) -> None:
        """Evaluate the alarms, then the signals, and apply fired actions at once."""
        if not self.signals:
            return
        observables = dict(fields.observables) if fields is not None else {}
        alarm_values: dict[str, float | None] = {}
        needed = {rule.alarm for rule in self.signals if rule.enabled}
        for name in needed:
            alarm = self.alarms[name]
            alarm_values[name] = evaluate_alarm(
                alarm,
                solver,
                observables,
                accepted_step=accepted_step,
                snapshots=self.alarm_snapshots,
            )
        fired = evaluate_signals(self.signals, self.alarms, alarm_values)
        if not fired:
            return
        logger = solver.logger
        actions: list[ControlAction] = []
        for rule, acts in fired:
            log_control(
                logger,
                accepted_step=accepted_step,
                t=t,
                detail=f"signal={rule.id} fire hold={rule.hold}",
            )
            actions.extend(acts)
        apply_control_actions(
            self,
            solver,
            actions,
            t=t,
            accepted_step=accepted_step,
        )

    def step(
        self,
        solver: BaseSolver,
        *,
        t: float,
        accepted_step: int,
        dt: float,
        fields: Fields | None = None,
    ) -> None:
        """
        Evaluate the bindings and consumers, then the alarms and signals.

        The method applies the queued actions first. It evaluates the bindings when the
        run has any or an action set an override. It then runs the signals and syncs the
        stop reason across ranks. It mutates ``fields`` through the binding consumers.

        Args:
            solver: The solver to drive.
            t: Time in the case's units, which is what a track is authored in.
            accepted_step: The accepted step number.
            dt: Time step in the case's units.
            fields: The carrier that spatial bindings write to. ``None`` is valid when
                no binding needs it.
        """
        pending = self.pending_actions
        self.pending_actions = []
        set_overrides = apply_control_actions(
            self,
            solver,
            pending,
            t=t,
            accepted_step=accepted_step,
        )

        if self.compiled_bindings or set_overrides:
            self.apply_bindings(
                solver,
                fields,
                t=t,
                accepted_step=accepted_step,
                dt=dt,
                set_overrides=set_overrides,
            )

        self._run_signals(solver, fields, t=t, accepted_step=accepted_step)
        sync_control_stop_reason(solver)

    def apply_bindings(
        self,
        solver: BaseSolver,
        fields: Fields | None,
        *,
        t: float,
        accepted_step: int,
        dt: float,
        set_overrides: dict[str, float] | None = None,
    ) -> None:
        """
        Evaluate every binding at ``(t, accepted_step)`` and apply what they drive.

        The method covers the tracks and nothing else: no actions, alarms or signals.
        :meth:`step` calls it after an accepted step. The run half calls it once before the
        first step, so that step is driven too.

        Args:
            solver: The solver to drive.
            fields: The carrier that spatial bindings write to.
            t: Time in the case's units.
            accepted_step: The accepted step number.
            dt: Time step in the case's units.
            set_overrides: Absolute values from ``set`` actions, by dotted binding path.

        Raises:
            RuntimeError: If a spatial binding is active and ``fields`` is ``None``.
        """
        repeat = accepted_step == self.last_applied_step
        slot_values, plan = evaluate_bindings(
            self.compiled_bindings,
            self.tracks,
            slot_targets=self.slot_targets,
            t=t,
            accepted_step=accepted_step,
            dt=dt,
            last_abs=self.prior_abs if repeat else self.last_abs,
            set_overrides=set_overrides or {},
            spatial_ndim=self.spatial_ndim,
        )
        if plan.needs_fields and fields is None:
            raise RuntimeError(
                "runtime control spatial bindings require a Fields carrier"
            )
        self._log_binding_edges(solver, slot_values, t=t, accepted_step=accepted_step)
        apply_binding_plan(solver, fields, plan)
        if not repeat:
            self.prior_abs = dict(self.last_abs)
        self.last_abs.update(slot_values)
        self.last_applied_step = accepted_step
