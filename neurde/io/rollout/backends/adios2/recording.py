# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ADIOS2 (BP5) backend of a recorder's rollout recording.

The file holds ``Adios2Recording``, which writes a rollout as a BP5 stream, and
``mesh_provenance_attributes``.

``recording_backend`` loads the module on its first use, so a run on HDF5 does not
import it. It is the counterpart of ``hdf5/writer.py`` behind the contract in
``backends/recording.py``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import yaml

from neurde.config.common.discretization import DiscretizationConfig
from neurde.fields.recording import RecordingLeaf, RecordingPayload
from neurde.io.rollout.attrs import (
    DISCRETIZATION_ATTR,
    LAST_COMPLETED_STEP_ATTR,
    ROLLOUT_STATUS_ATTR,
    SEGMENT_PRED_LENGTH_ATTR,
)
from neurde.io.rollout.backends.adios2.geometry import (
    geometry_variables,
    overlay_attributes,
)
from neurde.io.rollout.backends.adios2.writer import Adios2StepWriter
from neurde.io.rollout.backends.recording import RecordingBackend
from neurde.io.rollout.contract import IC_ROOT
from neurde.io.rollout.discretization_metadata import discretization_from_attr_text
from neurde.io.rollout.geometry_metadata import mesh_obstacle_records
from neurde.io.rollout.layout import (
    SIMULATION_CONFIG_FILE,
    grouped_disk_path,
    walk_mesoscopic_paths,
)
from neurde.io.rollout.read.bp import bp_steps_through_data_step, count_bp_data_steps
from neurde.logging.log_tags import LogTag
from neurde.runtime.distributed.collectives import barrier

if TYPE_CHECKING:
    from neurde.io.gather.recorder import ResultRecorder
    from neurde.io.rollout.geometry_metadata import RecordingGeometry


def mesh_provenance_attributes(obstacles: Iterable[Any] | None) -> dict[str, str]:
    """
    Build the BP attributes that record the provenance of mesh obstacles.

    The attributes hold no mask arrays, because the HDF5 file stores those.

    Args:
        obstacles: The run's obstacles, or ``None``. Only mesh obstacles contribute.

    Returns:
        The attributes by name. The mapping is empty when no mesh obstacle exists.
    """
    records = mesh_obstacle_records(obstacles)
    if not records:
        return {}
    attrs = {"geometry_mesh_count": str(len(records))}
    for index, record in enumerate(records):
        attrs[f"geometry_mesh_{index}"] = json.dumps(record["provenance"])
    return attrs


class Adios2Recording(RecordingBackend):
    """
    A rollout recorded as a BP5 stream, one ADIOS2 step per saved step.

    The time axis of the stream is open-ended. The stream is neither pre-sized nor grown
    or trimmed. The engine overlaps its own I/O (``io.adios2.parameters.AsyncWrite``),
    so no Python write queue exists to drain.

    The first step holds no frame. It holds the initial condition under
    ``initial_conditions/``, as in an HDF5 file, and the run's geometry. A remask
    appends a step of geometry alone. Every later step is a frame. A reader therefore
    stacks the time axis of the HDF5 file: the recorded frames, with the initial
    condition outside it. A resumed run appends after the frames its checkpoint covers.

    Args:
        recorder: The recorder that owns the backend and the rollout it records.
    """

    name = "adios2"
    suffix = ".bp"

    def __init__(self, recorder: ResultRecorder) -> None:
        super().__init__(recorder)
        self._stream: Adios2StepWriter | None = None

    @property
    def stream(self) -> Adios2StepWriter:
        """The open BP stream."""
        if self._stream is None:
            raise RuntimeError("the ADIOS2 stream is not open")
        return self._stream

    @property
    def is_open(self) -> bool:
        """Whether the BP stream is open."""
        return self._stream is not None

    def open(
        self,
        *,
        output_address: str,
        initial: RecordingPayload,
        attributes: Mapping[str, str | int | float],
        geometry: RecordingGeometry,
        obstacles: Sequence[Any] | None,
        pred_length: int,
        output_device: torch.device,
        save_config: dict[str, object] | None,
        save_dir: Path,
        resume_completed_sim_steps: int | None,
    ) -> None:
        """
        Open the BP stream and write the initial state.

        A fresh run writes the initial state, with the run's geometry, as the first
        step. A resumed run appends the checkpoint's state after the frames it keeps. If
        a resume is requested and the stream does not exist, the method logs a warning
        and creates a new stream.

        Args:
            output_address: Path of the ``.bp`` output.
            initial: The state to write first, in the units of the case. It is the
                initial state for a fresh run and the checkpoint's state for a resumed
                one.
            attributes: What the stream says about the run. The stream keeps them with
                the mesh provenance of the obstacles.
            geometry: The solid mask and the overlays that the run starts with.
            obstacles: The geometry of the obstacles of the run, or ``None`` without
                obstacles. Only mesh obstacles add provenance to the stream.
            pred_length: Not used. The stream has no fixed time axis.
            output_device: The device on which the recorder prepares values before they
                are written.
            save_config: The run's configuration. The master rank of a fresh run writes
                it as YAML to ``save_dir``. ``None`` writes no file.
            save_dir: The directory of the ``SIMULATION_CONFIG_FILE`` file.
            resume_completed_sim_steps: The number of completed steps of the run that a
                resumed run continues, or ``None`` for a fresh run.
        """
        rec = self.recorder
        resuming = (
            resume_completed_sim_steps is not None and Path(output_address).exists()
        )
        if resume_completed_sim_steps is not None and not resuming:
            rec.logger.warning(
                "%s Resume requested but %s not found. Creating a new stream.",
                LogTag.RECORD,
                output_address,
            )
        prep_t0 = time.perf_counter()
        keep_steps = None
        if resuming:
            keep_steps = self._steps_to_keep(output_address, resume_completed_sim_steps)
            rec.logger.info(
                "Reopening %s for resume (completed=%d steps)",
                output_address,
                resume_completed_sim_steps,
            )
        else:
            rec.logger.info("Saving results to %s", output_address)
        self._stream = Adios2StepWriter(
            output_path=output_address,
            process_config=rec.process_config,
            domain_decomposition=rec.context.layout,
            io_config=rec.io_config,
            extra_attributes=self.metadata_attributes(attributes, obstacles),
            mode="write" if keep_steps is None else "append",
            append_after_steps=keep_steps,
        )
        if (
            keep_steps is None
            and save_config is not None
            and rec.process_config.is_master
        ):
            with open(save_dir / SIMULATION_CONFIG_FILE, "w") as file:
                yaml.dump(save_config, file, sort_keys=True)
        barrier(rec.process_config.world_size)

        rec.rollout_perf.io_file_prep_s = time.perf_counter() - prep_t0
        write_t0 = time.perf_counter()
        step = self._step_payload(
            initial.filter_to_device(rec.record_policy, device=output_device),
            output_device,
        )
        if keep_steps is None:
            # The initial state is a step of its own, not a frame; the run's geometry
            # rides with it.
            first = {f"{IC_ROOT}/{path}": value for path, value in step.items()}
            if rec.process_config.is_master:
                first.update(geometry_variables(geometry, obstacles))
            self.stream.write_step(first, overlay_attributes(geometry))
        else:
            # The state the checkpoint holds fills the frame an interrupted job may
            # have computed but not flushed: it replaces whatever followed the kept
            # frames.
            self.stream.write_step(step)
        rec.rollout_perf.io_writes_s += time.perf_counter() - write_t0

    def _steps_to_keep(self, output_address: str, completed: int) -> int:
        """Count the BP steps that a resumed stream keeps."""
        on_disk = count_bp_data_steps(output_address)
        wanted = max(completed - 1, 0)
        if on_disk < wanted:
            self.recorder.logger.warning(
                "%s %s holds %d frames but the checkpoint is at step %d; "
                "a stream has no gaps, so the missing steps stay missing.",
                LogTag.RECORD,
                output_address,
                on_disk,
                completed,
            )
        kept = bp_steps_through_data_step(output_address, min(wanted, on_disk))
        return 0 if kept is None else kept

    def write_step(
        self,
        index: int,
        payload: RecordingPayload,
        pred_length: int,
        output_device: torch.device,
    ) -> None:
        """
        Write one frame as a BP step.

        Args:
            index: Not used. The stream is open-ended and has no time slot to select.
            payload: The snapshot to write.
            pred_length: Not used. The stream has no fixed time axis.
            output_device: The device on which the recorder prepares values before they
                are written.
        """
        self.stream.write_step(self._step_payload(payload, output_device))

    def write_metadata(self, metadata: Mapping[str, object]) -> None:
        """
        Stamp file-level metadata as BP attributes.

        Args:
            metadata: The attribute values by attribute name.
        """
        self.stream.write_metadata(metadata)

    def discretization(self) -> DiscretizationConfig | None:
        """
        Return the discretization stored in the stream's attributes.

        Returns:
            The discretization, or ``None`` when the stream is closed or holds none.
        """
        raw = (
            self.stream.extra_attributes.get(DISCRETIZATION_ATTR)
            if self._stream
            else None
        )
        return discretization_from_attr_text(raw) if raw else None

    def estimated_drain_seconds(self) -> float:
        """
        Estimate the time to flush the step in flight.

        Returns:
            The time in seconds, ``0.0`` when the stream is closed.
        """
        return 0.0 if self._stream is None else self.stream.estimated_drain_seconds()

    def record_geometry(self, slot: int, recording_geometry: RecordingGeometry) -> None:
        """
        Append a step that holds the new geometry alone, before the frame it applies to.

        A reader counts the frames that it has passed to find the slot of the geometry,
        so *slot* is not stored. The mesh solids stay with the initial step. Only the
        master rank writes.

        Args:
            slot: Not used. The step is in the stream before the frame of that slot.
            recording_geometry: The new masks and overlays.
        """
        if not self.recorder.process_config.is_master:
            return
        self.stream.write_step(
            geometry_variables(recording_geometry, None),
            overlay_attributes(recording_geometry),
        )

    def close(self) -> None:
        """Close the stream after all ranks reach a barrier."""
        close_t0 = time.perf_counter()
        barrier(self.recorder.process_config.world_size)
        self.stream.close()
        self._stream = None
        self.recorder.rollout_perf.io_close_s = time.perf_counter() - close_t0

    def abort(self, status: str) -> None:
        """
        Close the stream of a rollout that failed or was interrupted.

        The method stamps the status, the last completed step and the segment length as
        attributes. It logs a failure of the stamp or of the close and goes on.

        Args:
            status: The rollout status, stamped as ``neurde_rollout_status``.
        """
        io = self.recorder.rollout_io
        attrs: dict[str, object] = {
            ROLLOUT_STATUS_ATTR: status,
            LAST_COMPLETED_STEP_ATTR: io.global_step_index(io.last_recorded_sim_step),
        }
        if io.pred_length is not None:
            attrs[SEGMENT_PRED_LENGTH_ATTR] = io.pred_length
        try:
            if self._stream is not None:
                self.write_metadata(attrs)
        except Exception as exc:  # abort is cleanup of a failed rollout: log, go on
            self.recorder.logger.warning(
                "%s Could not write rollout abort attrs: %s", LogTag.RECORD, exc
            )
        try:
            self.close()
        except Exception as exc:  # abort is cleanup of a failed rollout: log, go on
            self.recorder.logger.warning(
                "%s ADIOS2 writer abort failed: %s", LogTag.RECORD, exc
            )
            self._stream = None

    def metadata_attributes(
        self,
        attributes: Mapping[str, str | int | float],
        obstacles: Sequence[Any] | None,
    ) -> dict[str, str]:
        """
        Build the run's attributes for the BP stream.

        Args:
            attributes: What the stream says about the run.
            obstacles: The geometry of the obstacles of the run, or ``None`` without
                obstacles. Mesh obstacles add provenance.

        Returns:
            The attributes of the run and the mesh provenance, each value as a string.
        """
        attrs = {**attributes, **mesh_provenance_attributes(obstacles)}
        return {key: str(value) for key, value in attrs.items()}

    def _step_payload(
        self,
        payload: RecordingPayload,
        output_device: torch.device,
    ) -> dict[str, RecordingLeaf]:
        # ADIOS BP5 supports ``/`` in variable names so the same grouped
        # paths the HDF5 writer produces work here too. ``mesoscopic`` may
        # be nested (``mesoscopic["dists"]``); ``walk_mesoscopic_paths``
        # flattens that into the right disk paths.
        step_payload: dict[str, RecordingLeaf] = {}
        for key, var in payload.observables.items():
            value = self.recorder.prepare_entry_value(var, output_device)
            step_payload[grouped_disk_path("observables", key)] = value
        for path, var in walk_mesoscopic_paths(payload.mesoscopic):
            value = self.recorder.prepare_entry_value(var, output_device)
            step_payload[path] = value
        for source, bag in payload.flat_bags():
            for key, var in bag.items():
                if isinstance(var, dict):
                    continue
                value = self.recorder.prepare_entry_value(var, output_device)
                step_payload[grouped_disk_path(source, key)] = value
        return step_payload
