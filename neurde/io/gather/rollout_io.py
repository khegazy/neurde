# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold ``RolloutIOState``, the time-axis state and pending metadata of a recording.

``ResultRecorder`` owns the state, and the HDF5 and ADIOS2 backends read its fields. The
file is separate so that the state does not depend on the recorder, which imports it.
The recorder's methods hold the logic. The state class holds the fields and two small
helpers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from neurde.io.gather.time_axis import TimeAxisSession


@dataclass
class RolloutIOState:
    """
    The time-axis state and the pending metadata of one rollout recording.

    ``ResultRecorder`` owns it as ``rollout_io``. The open file or stream belongs to the
    :class:`~neurde.io.rollout.backends.recording.RecordingBackend`.

    Args:
        output_path: The path of the open output, or ``None`` before one opens.
        pred_length: The time slots of the whole rollout, or ``None`` when no output is
            open.
        write_offset: The steps already on disk when a resumed run continues. ``0`` for
            a fresh run.
        time_axis: The time-axis session of the rollout, or ``None`` before the recorder
            attaches one.
        time_axis_expandable: Whether the time axis can grow. It is true when the
            session is expandable and the backend pre-sizes the axis.
        pending_finish_attrs: The completion attributes that the merge writes at close,
            or ``None``.
        pending_summary: The adaptive-run summary that the merge writes, with the keys
            ``accepted_steps``, ``stop_reason`` and ``elapsed_time``. ``None`` when
            staged none.
        last_recorded_sim_step: The step that the recorder last wrote to a file.
        current_sim_step: The step that the recorder is writing.
    """

    output_path: str | None = None
    pred_length: int | None = None
    write_offset: int = 0
    time_axis: TimeAxisSession | None = None
    time_axis_expandable: bool = False
    pending_finish_attrs: dict[str, Any] | None = None
    pending_summary: dict[str, Any] | None = None
    last_recorded_sim_step: int = 0
    current_sim_step: int = 0

    def reset_session(self) -> None:
        """
        Clear the output path, the pending metadata and the step counters.

        The method closes no file. It keeps ``time_axis`` and ``time_axis_expandable``.
        """
        self.output_path = None
        self.pred_length = None
        self.write_offset = 0
        self.pending_finish_attrs = None
        self.pending_summary = None
        self.last_recorded_sim_step = 0
        self.current_sim_step = 0

    def global_step_index(self, t_step: int) -> int:
        """
        Return the file step index of a step of this segment.

        Args:
            t_step: The step of the current segment.

        Returns:
            ``t_step`` plus ``write_offset``.
        """
        return t_step + self.write_offset
