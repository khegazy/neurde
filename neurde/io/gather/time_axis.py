# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the time-axis capacity policy of a gather rollout and its session.

A solver with a known step count uses ``FixedSlots``. An adaptive run uses
``AdaptiveSlots``, which grow from the running ``min_dt`` and can trim at the end. The
backends keep their own resize and trim code in ``neurde.io.rollout.backends.hdf5``.

The recorder owns one session for each rollout, and the backends call its hooks. The
file holds the slot arithmetic too. It is separate from the backends, which resize the
files.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from neurde.config.components.io import IOConfig
from neurde.logging.log_tags import LogTag

if TYPE_CHECKING:
    from neurde.grid import TimeAxis
    from neurde.logging.stdio import NeurdeProcessLog

ExpandFn = Callable[[int], Any]
TrimFn = Callable[[int], int]

DEFAULT_MAX_STEPS = 200_000
"""The accepted-step cap of an adaptive rollout whose grid states no step count."""

IMMINENT_GROWTH_SLOTS = 32
"""The free-slot margin at which the time axis grows, which avoids early resizes."""


def run_max_steps(time: TimeAxis) -> int:
    """
    Return the accepted-step cap of an adaptive rollout.

    Args:
        time: The time axis of the run.

    Returns:
        The step count that *time* states, or ``DEFAULT_MAX_STEPS`` when it states none.
    """
    return DEFAULT_MAX_STEPS if time.steps is None else time.steps


def record_length_headroom(record_length: int) -> int:
    """
    Return the extra slots to add when the time axis expands.

    Args:
        record_length: The slots that the axis needs. A value below 1 counts as 1.

    Returns:
        The larger of 64 and 5 percent of *record_length*, rounded up.
    """
    length = max(record_length, 1)
    return max(64, math.ceil(length * 0.05))


def project_record_length(
    accepted_step: int,
    current_time: float,
    t_end: float,
    min_dt: float,
    *,
    safety_factor: float = 1.1,
) -> int:
    """
    Return an upper bound on the accepted steps that a rollout needs to reach ``t_end``.

    The bound uses the running minimum ``dt`` that the rollout observed.

    Args:
        accepted_step: The accepted steps so far.
        current_time: The time that the run reached.
        t_end: The end time. It has the unit of *current_time*.
        min_dt: The smallest step observed, in the unit of *current_time*.
        safety_factor: The multiplier on the projected remaining steps.

    Returns:
        *accepted_step* when *min_dt* is 0 or less or the run reached *t_end*. Otherwise
        *accepted_step* plus the projected remaining steps.
    """
    if min_dt <= 0.0 or current_time >= t_end:
        return accepted_step
    remaining = math.ceil(max(0.0, t_end - current_time) / min_dt * safety_factor)
    return accepted_step + remaining


def expanded_record_length(
    needed: int,
    current: int,
    *,
    cap: int,
) -> int:
    """
    Return the next time-axis reservation size, as one jump to the need plus headroom.

    Args:
        needed: The slots that the axis needs. A value below 1 counts as 1.
        current: The slots that the axis holds. A value below 1 counts as 1.
        cap: The largest size. A cap below *current* gives *current*.

    Returns:
        The larger of the need plus its headroom and *current* plus 1, at most the cap.
    """
    need = max(needed, 1)
    cur = max(current, 1)
    headroom = record_length_headroom(need)
    grown = max(need + headroom, cur + 1)
    return min(grown, max(cap, cur))


@dataclass(frozen=True)
class FixedSlots:
    """
    The policy of a rollout with a known time-axis length. The axis never grows.

    Args:
        pred_length: The time slots of the axis.
    """

    pred_length: int


@dataclass(frozen=True)
class AdaptiveSlots:
    """
    The policy of an adaptive run with an end time and a running ``min_dt``.

    The two project the accepted-step count, which the run does not know in advance.

    Args:
        t_end: The end time of the run, in the unit of the time axis.
        max_steps: The cap on the accepted steps.
        project_safety_factor: The multiplier on the projected remaining steps.
    """

    t_end: float
    max_steps: int
    project_safety_factor: float = 1.25


class TimeAxisSession:
    """
    The mutable time-axis reservation state of one gather rollout.

    Args:
        policy: The capacity policy of the rollout.
        expandable: Whether the axis can grow during the rollout.
        trim_unused: Whether the session trims the unused slots at the end.
        reserved: The time slots reserved now. A negative value counts as 0.

    Attributes:
        policy: The capacity policy of the rollout.
        expandable: Whether the axis can grow during the rollout.
        trim_unused: Whether the session trims the unused slots at the end.
        reserved: The time slots reserved now.
        min_dt: The smallest positive step seen. ``inf`` before the first step.
        max_file_index: The highest file index saved, counted from 0. ``-1`` before the
            first save.
    """

    def __init__(
        self,
        policy: FixedSlots | AdaptiveSlots,
        *,
        expandable: bool,
        trim_unused: bool,
        reserved: int,
    ) -> None:
        self.policy = policy
        self.expandable = expandable
        self.trim_unused = trim_unused
        self.reserved = max(reserved, 0)
        self.min_dt = float("inf")
        self.max_file_index = -1

    @classmethod
    def fixed(cls, pred_length: int) -> TimeAxisSession:
        """
        Return a session with a fixed slot count that neither grows nor trims.

        Args:
            pred_length: The time slots of the axis. A value below 1 counts as 1.

        Returns:
            The session.
        """
        n = max(pred_length, 1)
        return cls(
            FixedSlots(pred_length=n),
            expandable=False,
            trim_unused=False,
            reserved=n,
        )

    @classmethod
    def for_time(
        cls,
        time: TimeAxis,
        io_cfg: IOConfig,
        *,
        reserved: int | None = None,
        max_steps: int | None = None,
    ) -> TimeAxisSession:
        """
        Return the session of a rollout over *time*, with the policy of *io_cfg*.

        An adaptive axis with an end time runs to it, in at most *max_steps* accepted
        steps. Any other axis has a known step count and a fixed slot count. The axis
        grows only when ``io.expandable_time_axis`` and ``io.adaptive_time_slots`` are
        both set.

        Args:
            time: The time axis of the rollout.
            io_cfg: The ``io:`` block. It sets the growth and the trim.
            reserved: The slots to allocate up front. ``None`` uses the step cap.
            max_steps: The cap on the accepted steps. ``None`` uses the step count of
                the axis, or ``DEFAULT_MAX_STEPS`` when the axis states none.

        Returns:
            The session.
        """
        t_end = time.end_time
        expandable = (
            io_cfg.expandable_time_axis
            and io_cfg.adaptive_time_slots
            and t_end is not None
        )
        cap = max_steps if max_steps is not None else run_max_steps(time)

        slots = reserved if reserved is not None else cap
        if t_end is None:
            return cls.fixed(max(slots, 1))
        return cls(
            AdaptiveSlots(t_end=t_end, max_steps=cap),
            expandable=expandable,
            trim_unused=io_cfg.trim_unused_time_slots,
            reserved=max(slots, 1),
        )

    def note_dt(self, dt: float) -> None:
        """
        Track the smallest positive step.

        Args:
            dt: The accepted step. A value of 0 or less, or ``None``, does not count.
        """
        value = float(dt or 0.0)
        if value > 0.0:
            self.min_dt = min(self.min_dt, value)

    def note_saved(self, accepted_step: int) -> None:
        """
        Track the highest saved step.

        Args:
            accepted_step: The file step that the writer saved, counted from 1.
        """
        self.max_file_index = max(self.max_file_index, accepted_step - 1)

    @property
    def used_slots(self) -> int:
        """The time slots that the saves have used."""
        return max(self.max_file_index + 1, 0)

    def ensure_capacity(
        self,
        accepted_step: int,
        current_time: float,
        *,
        current_length: int,
        expand: ExpandFn,
    ) -> None:
        """
        Grow the time axis when the adaptive projection exceeds its capacity.

        The method does nothing in any of these cases. The session is not expandable.
        The policy is not adaptive. The file length is 0 or less. The step is within the
        length and more than ``IMMINENT_GROWTH_SLOTS`` slots remain. Otherwise the
        method projects the steps still needed, calls *expand* with the target length
        and records it as ``reserved``. The recorder calls it only for a backend that
        pre-sizes its time axis.

        Args:
            accepted_step: The file step, counted from 1.
            current_time: The time that the run reached, in the unit of the time axis.
            current_length: The slots that the file holds now.
            expand: The function that grows the file to a new length in slots.

        Raises:
            RuntimeError: If the step passes the file length and the axis cannot grow.
        """
        if not self.expandable or not isinstance(self.policy, AdaptiveSlots):
            return
        if current_length <= 0:
            return

        imminent = IMMINENT_GROWTH_SLOTS
        slots_remaining = current_length - accepted_step
        if accepted_step <= current_length and slots_remaining > imminent:
            return

        cap = self.policy.max_steps
        needed_slots = max(accepted_step + imminent, current_length + 1)
        projected = project_record_length(
            accepted_step,
            current_time,
            self.policy.t_end,
            self.min_dt,
            safety_factor=self.policy.project_safety_factor,
        )
        if accepted_step + imminent >= projected:
            needed_slots = max(needed_slots, projected)
        target = min(
            cap,
            expanded_record_length(needed_slots, current_length, cap=cap),
        )
        if target <= current_length:
            if accepted_step > current_length:
                raise RuntimeError(
                    f"Rollout record capacity exhausted at accepted step "
                    f"{accepted_step} (reserved {current_length}, cap {cap}). "
                    "Increase max_steps."
                )
            return

        expand(target)
        self.reserved = target

    def finalize_trim(
        self,
        *,
        trim: TrimFn | None,
        logger: NeurdeProcessLog | None = None,
    ) -> int:
        """
        Trim the unused reserved slots.

        The method trims only when ``trim_unused`` is set, *trim* is given, and the used
        slots are fewer than the reserved ones. It logs the trim when *logger* is given.

        Args:
            trim: The function that shrinks the file to a number of slots and returns
                the number of datasets that it trimmed. ``None`` skips the trim.
            logger: The logger that reports the trim, or ``None``.

        Returns:
            The number of used slots.
        """
        used = self.used_slots
        if not self.trim_unused or trim is None or used <= 0:
            return used
        if self.reserved > 0 and used < self.reserved:
            trimmed = trim(used)
            if logger is not None:
                logger.info(
                    "%s trimmed %d datasets to %d time slots (reserved %d)",
                    LogTag.RECORD,
                    trimmed,
                    used,
                    self.reserved,
                )
            self.reserved = used
        return used


__all__ = [
    "AdaptiveSlots",
    "FixedSlots",
    "TimeAxisSession",
]
