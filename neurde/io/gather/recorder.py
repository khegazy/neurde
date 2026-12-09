# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold ``ResultRecorder``, which stages the steps of a rollout for a backend.

The recorder stages the time axis, filters and canonicalizes the fields of each step,
and hands them to the open rollout backend. The solver and the backends
all hold it. It reads the context and the log of the run and nothing else: the solver
hands it the state and the geometry in the units of the case. It composes ``RolloutIOState``, ``RolloutPerfStats`` and
``RolloutTelemetry``, which stay in their own files. It is one file because the
time-axis calls, the filtering and the merge share its state.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psutil
import torch

from neurde.config.common.discretization import DiscretizationConfig
from neurde.config.components.io import IOConfig
from neurde.fields.recording import (
    MesoscopicBag,
    RecordingLeaf,
    RecordingPayload,
    RecordPolicy,
)
from neurde.grid import TimeAxis, discretization_attributes
from neurde.io.gather.rollout_io import RolloutIOState
from neurde.io.gather.rollout_perf import RolloutPerfStats
from neurde.io.gather.telemetry import RolloutTelemetry
from neurde.io.gather.time_axis import TimeAxisSession
from neurde.io.rollout.backends.recording import RecordingBackend, recording_backend
from neurde.io.rollout.finalize import (
    build_rollout_summary_metadata,
)
from neurde.io.rollout.run_attributes import completion_attributes
from neurde.io.rollout.write import resolve_configured_rollout_backend
from neurde.logging.log_tags import LogTag
from neurde.runtime.distributed.process import ProcessConfig, single_process_config
from neurde.utils.dict_utils import (
    append_nested_leaf,
    merge_nested_leaves,
    transform_nested_leaves_inplace,
)
from neurde.utils.fs import ensure_dir, resolve_user_path

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from neurde.context.context import NeurdeContext
    from neurde.io.rollout.geometry_metadata import RecordingGeometry
    from neurde.logging import NeurdeProcessLog


class ResultRecorder:
    """
    The recorder of a run: it stages each step for the open recording backend.

    Without a file, it keeps the forecast in memory when ``record_forecast`` is on.

    Args:
        context: The context of the run. The recorder reads the layout, the units and
            the precision from it.
        logger: The process log of the run.

    Attributes:
        context: The context of the run.
        logger: The process log of the run.
        save_results: Whether the current rollout writes a file.
        rollout_perf: The timers and memory peaks of the rollout.
        rollout_io: The time-axis state and pending metadata of the rollout.
        process_config: The rank, device and launch metadata. A single-process config
            until ``make_output_file`` receives another.
        io_config: The ``io:`` block of the current rollout.
        backend: The recording backend of the current rollout, or ``None`` when no file
            is written.
        process: The handle of this process, which the memory peaks read.
        telemetry: The summaries of the timers and the peaks.
        rollout_save_config: The config dict that the rollout saves with the results, or
            ``None`` when the caller passed none.
        output_device: The device on which the recorder prepares recorded values.
        results: The in-memory forecast, a dict of bags by partition. ``None`` until the
            first recorded step.
        resume_completed_sim_steps: The accepted steps that earlier runs completed.
            ``0`` for a fresh run.
        total_pred_length: The steps of the whole rollout, those of earlier runs
            included.
        record_policy: The leaves of each partition that the recorder keeps. It is the
            user's override over what the specs of the boundaries, obstacles and forcing
            already record, so it opens everything by default.
        record_forecast: Whether the recorder keeps the forecast in memory when no file
            is written. It starts ``False``: a rollout that no caller asked for a
            forecast leaves the last accepted state on the carrier.
        record_forecast_every: The step cadence of the in-memory forecast. ``None``
            turns the cadence off.
        record_forecast_steps: The explicit steps of the in-memory forecast. An empty
            list leaves the choice to ``record_forecast_every``.
        recorded_forecast_steps: The steps that the in-memory forecast holds so far.
        save_dir: The directory of the saved results, or ``None`` before the output
            opens.
    """

    context: NeurdeContext
    logger: NeurdeProcessLog
    rollout_perf: RolloutPerfStats
    rollout_io: RolloutIOState

    def __init__(self, context: NeurdeContext, logger: NeurdeProcessLog) -> None:
        self.context = context
        self.logger = logger
        self.save_results = False
        self.rollout_perf = RolloutPerfStats()
        self.rollout_io = RolloutIOState()
        self.process_config = single_process_config(device=context.numeric.device)
        self.io_config: IOConfig = IOConfig()
        self.backend: RecordingBackend | None = None
        self.process = psutil.Process(os.getpid())
        self.telemetry = RolloutTelemetry(self)
        self.rollout_save_config: dict[str, Any] | None = None
        self.output_device: torch.device = torch.device("cpu")
        self.results: dict[str, Any] | None = None
        # How far a resumed run had already got, and how long the whole forecast
        # is. Both are this rollout's bookkeeping.
        self.resume_completed_sim_steps = 0
        self.total_pred_length: int | None = None
        # The boundaries, obstacles and forcing record what their specs say to:
        # the policy here is the user's override on top, so it opens by default
        # rather than closing everything the catalog already allowed.
        self.record_policy = RecordPolicy()
        self.record_forecast = False
        self.record_forecast_every: int | None = 1
        self.record_forecast_steps: list[int] = []
        self.recorded_forecast_steps: list[int] = []
        self.save_dir: Path | None = None
        # An obstacle moved or a mask was rebuilt since the last frame that went to the
        # file, so the next one records the geometry that it was computed with.
        self.geometry_changed = False

    @property
    def backend_name(self) -> str:
        """The open (or last opened) recording backend's name, ``"none"`` before one."""
        return "none" if self.backend is None else self.backend.name

    def configure_time_axis_session(
        self,
        time: TimeAxis,
        io_config: IOConfig,
        *,
        reserved: int | None = None,
        max_steps: int | None = None,
    ) -> TimeAxisSession:
        """
        Attach a time-axis session to this rollout, over *time*.

        The session follows the capacity policy of *io_config*. See
        :meth:`TimeAxisSession.for_time`. The axis can grow only when the backend
        pre-sizes it.

        Args:
            time: The time axis of the rollout.
            io_config: The ``io:`` block.
            reserved: The slots to allocate up front. ``None`` uses the step cap.
            max_steps: The cap on the accepted steps of an adaptive run. ``None`` uses
                the step count of the axis.

        Returns:
            The session, which the method also stores as ``rollout_io.time_axis``.
        """
        session = TimeAxisSession.for_time(
            time,
            io_config,
            reserved=reserved,
            max_steps=max_steps,
        )
        self.rollout_io.time_axis = session
        # Only a backend that pre-sizes its time axis can grow it.
        self.rollout_io.time_axis_expandable = (
            session.expandable
            and recording_backend(
                resolve_configured_rollout_backend(io_config)
            ).resizes_time_axis
        )
        return session

    def async_drain_seconds(self) -> float:
        """
        Estimate the time to drain the open backend.

        The value is
        :meth:`~neurde.io.rollout.backends.recording.RecordingBackend.estimated_drain_seconds`.

        Returns:
            The estimated drain time in seconds. Zero when no backend is open.
        """
        return 0.0 if self.backend is None else self.backend.estimated_drain_seconds()

    def step_seconds(self, t_step: int) -> float:
        """
        Return the mean simulation-step time of the rollout.

        The mean is the compute time divided by the steps after the first.

        Args:
            t_step: The accepted steps taken so far.

        Returns:
            The seconds per step. The value is 1.0 when ``t_step`` is 1 or less, or no
            compute time was recorded.
        """
        elapsed = self.rollout_perf.compute_s
        if t_step <= 1 or elapsed <= 0.0:
            return 1.0
        return elapsed / float(t_step - 1)

    def note_time_axis_dt(self, dt: float) -> None:
        """
        Pass an accepted step to the time-axis session.

        The method does nothing without a session.

        Args:
            dt: The accepted step, in the time unit of the case.
        """
        if self.rollout_io.time_axis is not None:
            self.rollout_io.time_axis.note_dt(dt)

    def note_time_axis_saved(self, accepted_step: int) -> None:
        """
        Tell the time-axis session which step the writer saved.

        The method does nothing without a session.

        Args:
            accepted_step: The file step, counted from 1.
        """
        if self.rollout_io.time_axis is not None:
            self.rollout_io.time_axis.note_saved(accepted_step)

    def ensure_time_axis_capacity(
        self, accepted_step: int, *, current_time: float
    ) -> None:
        """
        Grow a pre-sized time axis when the adaptive projection exceeds its capacity.

        The method acts only when a session exists, the rollout saves results, and the
        open backend pre-sizes its time axis.

        Args:
            accepted_step: The file step, counted from 1.
            current_time: The time that the run reached, in the time unit of the case.
        """
        backend = self.backend
        if self.rollout_io.time_axis is None or not self.save_results:
            return
        if backend is None or not backend.is_open or not backend.resizes_time_axis:
            return
        current_length = self.rollout_io.pred_length or 0
        if self.rollout_io.time_axis_expandable:
            physical = backend.time_axis_length()
            if physical is not None:
                current_length = physical
        self.rollout_io.time_axis.ensure_capacity(
            accepted_step,
            current_time,
            current_length=current_length,
            expand=backend.expand_time_axis,
        )

    def stage_rollout_summary(
        self,
        *,
        accepted_steps: int,
        stop_reason: str | None,
        elapsed_time: float,
    ) -> None:
        """
        Queue the adaptive-run summary for :meth:`merge_save_results`.

        Args:
            accepted_steps: The accepted steps of the whole run.
            stop_reason: Why the run stopped, or ``None`` when unknown.
            elapsed_time: The time that the run reached, in the time unit of the case.
        """
        self.rollout_io.pending_summary = {
            "accepted_steps": accepted_steps,
            "stop_reason": None if stop_reason is None else stop_reason,
            "elapsed_time": elapsed_time,
        }

    def _rollout_discretization_for_finalize(self) -> DiscretizationConfig:
        """Return the recorded discretization, or rebuild it from the context."""
        recorded = None if self.backend is None else self.backend.discretization()
        if recorded is not None:
            return recorded
        context = self.context
        return DiscretizationConfig.from_attr_dict(
            discretization_attributes(context.grid, context.time)
        )

    def _apply_adaptive_rollout_finalize(self) -> None:
        """
        Trim unused time-axis slots and write the adaptive-run summary metadata.

        This must run while the backend writer is still open, before close. A session
        with ``trim_unused=False`` skips this path and drops the pending summary.
        """
        session = self.rollout_io.time_axis
        backend = self.backend
        if session is not None and not session.trim_unused:
            self.rollout_io.pending_summary = None
            return

        used = 0
        if session is not None:
            if backend is not None and backend.resizes_time_axis and backend.is_open:
                reserved_before = session.reserved
                used = session.finalize_trim(
                    trim=backend.trim_time_axis, logger=self.logger
                )
                if (
                    reserved_before > 0
                    and used < reserved_before
                    and self.io_config.compact_after_trim
                ):
                    backend.compact()
            else:
                used = session.used_slots

        summary = self.rollout_io.pending_summary
        self.rollout_io.pending_summary = None
        if used <= 0 or backend is None or not backend.is_open:
            return

        accepted = int((summary or {}).get("accepted_steps", used))
        stop_reason = None if summary is None else summary.get("stop_reason")
        elapsed = None if summary is None else summary.get("elapsed_time")
        backend.write_metadata(
            build_rollout_summary_metadata(
                accepted_steps=accepted,
                time_slots_used=used,
                stop_reason=stop_reason,
                discretization=self._rollout_discretization_for_finalize(),
                elapsed_time=None if elapsed is None else float(elapsed),
            )
        )

    def _mesoscopic_for_recording(self, mesoscopic: MesoscopicBag) -> MesoscopicBag:
        """
        Apply the backend-independent policies to the mesoscopic output tree.

        * ``record_equilibria`` (default ``True``) keeps the ``*eq`` keys under
          ``dists`` only when it is on.
        * ``record_populations`` (default ``True``) keeps the non-equilibrium lattice
          populations (``F``, ``G``, ``F_collided``) only when it is on. Turning it off
          saves disk and omits the kinetic state that standard solver training needs.
          See ``docs/notes/plans/observable_only_lattice_bootstrap.md``.

        Args:
            mesoscopic: The mesoscopic bag of a payload.

        Returns:
            The bag with the filtered ``dists``.
        """
        if not mesoscopic:
            return mesoscopic
        dists = mesoscopic.get("dists")
        if not isinstance(dists, dict):
            return mesoscopic
        record_eq = self.io_config.record_equilibria
        record_dist = self.io_config.record_populations
        if record_eq and record_dist:
            return mesoscopic
        filtered_dists = {
            key: value
            for key, value in dists.items()
            if (key.endswith("eq") and record_eq)
            or (not key.endswith("eq") and record_dist)
        }
        if len(filtered_dists) == len(dists):
            return mesoscopic
        return {**mesoscopic, "dists": filtered_dists}

    def begin_rollout(
        self,
        save_config: dict[str, Any] | None,
        pred_length: int,
        io_config: IOConfig | None = None,
        resume_simulation: bool = False,
        resume_completed_sim_steps: int = 0,
        total_pred_length: int | None = None,
    ) -> None:
        """
        Install the recording policies of a rollout and reset its counters.

        A rollout that writes no file calls this method alone. It keeps the forecast in
        memory when ``record_forecast`` is on, and the policies of *io_config* filter
        that forecast. :meth:`make_output_file` calls it first.

        Args:
            save_config: The config dict that the rollout saves with the results.
                ``None`` saves none.
            pred_length: The steps of this segment. It is the default of
                *total_pred_length*.
            io_config: The ``io:`` block. ``None`` stands for a default ``IOConfig``.
            resume_simulation: Whether the rollout resumes from a checkpoint. When
                false, the resume offsets are 0.
            resume_completed_sim_steps: The accepted steps that earlier runs completed.
                The method uses it only when resuming.
            total_pred_length: The steps of the whole simulation, those of earlier runs
                included. ``None`` uses *pred_length*.
        """
        self.save_results = False
        self.rollout_save_config = (
            save_config if isinstance(save_config, dict) else None
        )
        self.resume_completed_sim_steps = (
            resume_completed_sim_steps if resume_simulation else 0
        )
        self.total_pred_length = (
            pred_length if total_pred_length is None else total_pred_length
        )
        self.io_config = io_config or IOConfig()
        self.telemetry.reset()
        self.rollout_io.reset_session()
        self.backend = None

    def make_output_file(
        self,
        initial: RecordingPayload,
        save_dir: str | Path,
        save_config: dict[str, Any] | None,
        pred_length: int,
        output_device: torch.device,
        process_config: ProcessConfig | None = None,
        io_config: IOConfig | None = None,
        resume_simulation: bool = False,
        resume_completed_sim_steps: int = 0,
        total_pred_length: int | None = None,
        output_path: str | Path | None = None,
        *,
        attributes: Mapping[str, str | int | float],
        geometry: RecordingGeometry,
        obstacles: Sequence[Any] | None,
    ) -> str:
        """
        Open the output file of a rollout and write its initial state.

        The method installs the policies as :meth:`begin_rollout` does. It then opens the
        backend that ``io.backend`` names and logs the IO mode. ``auto`` takes the
        backend from the suffix of *output_path*. It sets the write offset of a resumed
        run, creates the directories and writes the initial state.

        Args:
            initial: The state to write first, in the units of the case. It is the
                initial state of a fresh run and the state of the checkpoint of a
                resumed one.
            save_dir: The directory of the saved results.
            save_config: The config dict that the rollout saves with the results.
                ``None`` saves none.
            pred_length: The steps of this segment. It is the default of
                *total_pred_length*.
            output_device: The device on which the recorder prepares recorded values.
            process_config: The rank and launch metadata. ``None`` keeps the recorder's
                own.
            io_config: The ``io:`` block. ``None`` stands for a default ``IOConfig``.
            resume_simulation: Whether the rollout resumes from a checkpoint. When
                false, the resume offsets are 0.
            resume_completed_sim_steps: The accepted steps that earlier runs completed.
                The method uses it only when resuming.
            total_pred_length: The steps of the whole simulation, those of earlier runs
                included. ``None`` uses *pred_length*.
            output_path: The path of the rollout file.
            attributes: What the file says about the run: its identity, discretization,
                units, scales, solver and lattice. A backend stamps them on the file.
            geometry: The solid mask and the overlays that the run starts with.
            obstacles: The geometry of the obstacles of the run, or ``None`` without
                obstacles. Only mesh obstacles add provenance to the file.

        Returns:
            The path of the output file.

        Raises:
            ValueError: If *output_path* is ``None``.
        """
        if output_path is None:
            raise ValueError("a rollout that saves results needs an output_path")
        self.begin_rollout(
            save_config,
            pred_length,
            io_config,
            resume_simulation,
            resume_completed_sim_steps,
            total_pred_length,
        )
        self.save_results = True
        if total_pred_length is None:
            total_pred_length = pred_length
        if process_config is not None:
            self.process_config = process_config
        initial = initial.with_mesoscopic(
            self._mesoscopic_for_recording(initial.mesoscopic)
        )
        self.backend = recording_backend(
            resolve_configured_rollout_backend(
                self.io_config, hint_path=Path(output_path)
            )
        )(self)
        self.logger.info(
            "%s io mode: backend=%s, parallel_hdf5=%s, world_size=%s",
            LogTag.RECORD,
            self.backend.name,
            self.io_config.parallel_hdf5,
            self.process_config.world_size,
        )
        self.logger.info(
            "%s equilibrium serialization: %s",
            LogTag.RECORD,
            "enabled" if self.io_config.record_equilibria else "disabled",
        )
        self.logger.info(
            "%s population serialization: %s",
            LogTag.RECORD,
            "enabled" if self.io_config.record_populations else "disabled",
        )
        self.rollout_io.write_offset = (
            resume_completed_sim_steps if resume_simulation else 0
        )

        # Creating output file name and address
        resolved_output = resolve_user_path(output_path)
        ensure_dir(resolved_output.parent)
        output_address = str(resolved_output)
        self.save_dir = ensure_dir(resolve_user_path(save_dir))
        self.rollout_io.output_path = output_address
        self.output_device = output_device
        self.backend.open(
            output_address=output_address,
            initial=initial,
            attributes=attributes,
            geometry=geometry,
            obstacles=obstacles,
            pred_length=total_pred_length,
            output_device=output_device,
            save_config=save_config,
            save_dir=self.save_dir,
            resume_completed_sim_steps=(
                resume_completed_sim_steps if resume_simulation else None
            ),
        )
        self.rollout_io.pred_length = total_pred_length
        # The backend stored the geometry that the run starts with.
        self.geometry_changed = False
        return output_address

    def _filter_for_recording(self, payload: RecordingPayload) -> RecordingPayload:
        """
        Return the leaves of a payload that the recording policy keeps.

        The leaves stay where they are. The method filters through
        :attr:`record_policy`, where the ``"all"`` sentinel means everything in the
        source. ``mesoscopic`` can nest (``mesoscopic["dists"]``), and the walk keeps
        that structure so that the writer routes each leaf to the right disk path.

        Args:
            payload: The snapshot of one step.

        Returns:
            The filtered payload.
        """
        meso = self._mesoscopic_for_recording(payload.mesoscopic)
        return payload.with_mesoscopic(meso).filter(self.record_policy)

    def prepare_entry_value(
        self, value: RecordingLeaf, output_device: torch.device
    ) -> RecordingLeaf:
        """
        Prepare one leaf of a snapshot for the disk write.

        A tensor moves to the output device and takes its canonical
        domain-decomposition shape. Any other leaf is returned as it is.

        Args:
            value: The leaf.
            output_device: The device that receives a tensor.

        Returns:
            The prepared leaf.
        """
        if isinstance(value, torch.Tensor):
            value = value.to(output_device)
            value = self._canonicalize_dd_tensor_for_write(value)
        return value

    def _canonicalize_dd_tensor_for_write(self, value: torch.Tensor) -> torch.Tensor:
        """
        Give a domain-decomposition tensor a rank-local core shape for the disk write.

        A stable shape avoids shape drift between keys and steps, such as local plus
        halo on one step and global plus halo on another. That drift breaks the write on
        a shape mismatch. A full-domain tensor becomes the rank-local slab. A run
        without domain decomposition keeps its tensor.

        Args:
            value: The tensor to write.

        Returns:
            The tensor without halos, restricted to the rank's slab.
        """
        if not self.context.layout.enabled:
            return value

        global_grid = tuple(self.context.layout.global_grid)
        local_grid = tuple(self.context.layout.local_grid)
        if len(global_grid) == 0 or len(local_grid) == 0:
            return value
        spatial_dims = len(global_grid)
        if value.ndim < spatial_dims:
            return value

        sharded_axes = set(self.context.layout.sharded_axes)
        halo_widths = list(self.context.layout.halo_widths)
        if len(halo_widths) < spatial_dims:
            halo_widths.extend([0] * (spatial_dims - len(halo_widths)))
        halo_widths = list(halo_widths[:spatial_dims])

        local_with_halo = tuple(
            local_grid[i] + (2 * halo_widths[i] if i in sharded_axes else 0)
            for i in range(spatial_dims)
        )
        global_with_halo = tuple(
            global_grid[i] + (2 * halo_widths[i] if i in sharded_axes else 0)
            for i in range(spatial_dims)
        )

        def _strip_halos(tensor: torch.Tensor) -> torch.Tensor:
            slices = [slice(None)] * tensor.ndim
            first_spatial = tensor.ndim - spatial_dims
            for axis in range(spatial_dims):
                halo = halo_widths[axis] if axis in sharded_axes else 0
                if halo <= 0:
                    continue
                size = tensor.shape[first_spatial + axis]
                if size <= 2 * halo:
                    return tensor
                slices[first_spatial + axis] = slice(halo, size - halo)
            return tensor[tuple(slices)]

        spatial_grid = tuple(value.shape[-spatial_dims:])
        if spatial_grid == local_with_halo:
            value = _strip_halos(value)
            spatial_grid = tuple(value.shape[-spatial_dims:])
        elif spatial_grid == global_with_halo:
            value = _strip_halos(value)
            spatial_grid = tuple(value.shape[-spatial_dims:])

        # If a full-domain tensor reaches the recorder in DD mode, persist rank-local slab.
        if spatial_grid == global_grid:
            spatial_slice = self.context.layout.spatial_slice
            value = value[(..., *spatial_slice)]

        return value

    def initialize_recording(
        self,
        record_forecast: bool = False,
        record_forecast_every: int = 1,
        record_forecast_steps: list[int] | None = None,
        output_device: torch.device | str | None = None,
    ) -> None:
        """
        Reset the in-memory forecast and set its recording schedule.

        Args:
            record_forecast: Whether to keep the forecast in memory when no file is
                written. ``False`` keeps none, and the carrier keeps the last accepted
                state.
            record_forecast_every: The step cadence of the forecast.
            record_forecast_steps: The explicit steps of the forecast. ``None`` or an
                empty list leaves the choice to *record_forecast_every*.
            output_device: The device that holds the forecast. ``None`` keeps the
                current device.
        """
        self.results = None
        self.recorded_forecast_steps = []
        self.record_forecast = record_forecast
        self.record_forecast_every = record_forecast_every
        self.record_forecast_steps = (
            [] if record_forecast_steps is None else record_forecast_steps
        )
        if output_device is not None:
            self.output_device = torch.device(output_device)

    def _write_recording_step(
        self,
        t_step: int,
        payload: RecordingPayload,
        pred_length: int,
        geometry: RecordingGeometry | None,
    ) -> None:
        """Hand one rollout step's snapshot to the active backend."""
        io = self.rollout_io
        backend = self.backend
        if backend is None:
            raise RuntimeError("a rollout step was recorded with no backend open")
        if geometry is not None:
            backend.record_geometry(io.global_step_index(t_step) - 1, geometry)
            self.geometry_changed = False
        backend.write_step(
            io.global_step_index(t_step),
            backend.snapshot(self._filter_for_recording(payload)),
            io.pred_length or pred_length,
            self.output_device,
        )

    def record_results(
        self,
        t_step: int | torch.Tensor,
        payload: RecordingPayload,
        pred_length: int,
        geometry: RecordingGeometry | None = None,
    ) -> None:
        """
        Record one rollout step.

        With a file, the method hands the filtered snapshot to the backend. Without a
        file, it appends the snapshot to the in-memory forecast when ``record_forecast``
        is on and the step is scheduled. The step is scheduled when it is in
        ``record_forecast_steps``, or when that list is empty and the step is a multiple
        of ``record_forecast_every``.

        The payload has one bag for each partition. ``mesoscopic`` can nest ``dists``,
        and the writer flattens that to the matching on-disk path. The recorder records
        any new key in these bags by default. The ``record_<group>`` allowlists block
        specific keys when set to an explicit list.

        Args:
            t_step: The step of the simulation. The file index adds ``write_offset``.
            payload: The snapshot of the step.
            pred_length: The time slots of the rollout. A set ``rollout_io.pred_length``
                wins.
            geometry: The geometry that this frame was computed with, in the units of
                the case. The caller passes it when :attr:`geometry_changed` is set. A
                file records it as a change from this frame on. ``None`` leaves the
                geometry that the file holds.
        """
        if isinstance(t_step, torch.Tensor):
            t_step = int(t_step.detach().item())
        if self.save_results:
            self.rollout_io.current_sim_step = t_step
            _w0 = time.perf_counter()
            self._write_recording_step(t_step, payload, pred_length, geometry)
            self.rollout_perf.note_io_write(time.perf_counter() - _w0)
            self.rollout_io.last_recorded_sim_step = t_step
        elif self.record_forecast:
            record_every = self.record_forecast_every is not None
            record_every = record_every and t_step % self.record_forecast_every == 0
            record_every = record_every and len(self.record_forecast_steps) == 0
            record_times = t_step in self.record_forecast_steps
            if record_times or record_every:
                self.recorded_forecast_steps.append(t_step)
                # ``self.results`` is the in-memory forecast tape: the observables and
                # the mesoscopic bag, which is all a forecast returns. Mesoscopic is kept
                # nested so the final shape mirrors the on-disk layout
                # (``results["mesoscopic"]["dists"][key]`` is the list of
                # per-step F snapshots).
                # The tape is what the model predicted, not a file: the equilibria
                # and populations a rollout file leaves out (``record_equilibria``,
                # ``record_populations``) are still what a loss and a forecast
                # eval compare, so only the variable selection applies.
                snap = payload.filter(self.record_policy).to_device(
                    self.output_device, detach=False
                )
                if self.results is None:
                    self.results = {"observables": {}, "mesoscopic": {}}
                merge_nested_leaves(
                    self.results["observables"], snap.observables, append_nested_leaf
                )
                merge_nested_leaves(
                    self.results["mesoscopic"], snap.mesoscopic, append_nested_leaf
                )

    def note_geometry_changed(self) -> None:
        """
        Note that the geometry differs from the one the file last recorded.

        An obstacle moved or a mask was rebuilt. The solver reads the flag
        (:attr:`geometry_changed`) and passes the geometry with the next frame that goes
        to the file. That frame records the geometry that it was computed with, however
        many remasks came between it and the frame before, and a rollout whose geometry
        never changes records none.
        """
        self.geometry_changed = True

    def write_viz_sidecar(self) -> None:
        """
        Write the visualization sidecar of the open output.

        The method does nothing unless the rollout saves results and a backend exists.
        """
        if self.save_results and self.backend is not None:
            self.backend.write_viz_sidecar()

    @staticmethod
    def _combine_results(results: dict[str, Any]) -> None:
        """
        Stack the per-step lists of *results* along the time axis.

        The method walks the possibly nested results tape. A structure such as
        ``results["mesoscopic"]["dists"]["F"] = [...per-step F...]`` becomes one tensor
        in place, without flattening the on-disk hierarchy.

        Args:
            results: The in-memory forecast, by partition.
        """

        def _stack_leaf(key: str, val: list[Any]) -> torch.Tensor | list[Any]:
            del key
            if not val:
                return val
            first = val[0]
            if not isinstance(first, torch.Tensor) and not hasattr(first, "shape"):
                return val
            if len(first.shape) >= 3:
                if isinstance(first, torch.Tensor):
                    return torch.stack(val, dim=2)
                return torch.stack([torch.tensor(v) for v in val])
            return torch.stack(val, dim=-1)

        for bag in results.values():
            transform_nested_leaves_inplace(bag, _stack_leaf)

    def stage_rollout_finish_attrs(
        self,
        *,
        save_results: bool,
        interrupted: bool,
        accepted_steps: int,
        pred_length: int,
        total_pred_length: int,
        resume_completed_sim_steps: int,
    ) -> None:
        """
        Queue the resume and finish metadata for the open output.

        The merge writes it through ``backend.write_metadata``. The status is
        ``interrupted`` when a shutdown stopped the rollout and a resume can go on from
        it, and ``complete`` otherwise. The completed steps are
        *resume_completed_sim_steps* plus *accepted_steps*, so a rollout that ended
        before *pred_length* (a stop that runtime control asked for, or an abort) says
        how far it got and not how far it was meant to go.

        Args:
            save_results: Whether the rollout writes a file. When false, the method does
                nothing.
            interrupted: Whether a shutdown interrupted the rollout.
            accepted_steps: The steps that this rollout took.
            pred_length: The steps that this segment was meant to take.
            total_pred_length: The steps of the whole run.
            resume_completed_sim_steps: The accepted steps that earlier runs completed.
        """
        if not save_results:
            return
        self.rollout_io.pending_finish_attrs = completion_attributes(
            status="interrupted" if interrupted else "complete",
            completed_steps=resume_completed_sim_steps + accepted_steps,
            segment_pred_length=pred_length,
            total_pred_length=total_pred_length,
        )

    def abort_rollout_recording(self, *, status: str = "failed") -> None:
        """
        Drain the async writers and close the open files after an aborted rollout.

        The method does nothing without an open backend. It also clears the pending
        metadata and the time-axis session.

        Args:
            status: The rollout status that the backend stamps on the file.
        """
        backend = self.backend
        if backend is None or not backend.is_open:
            return
        self.logger.warning(
            "%s Aborting rollout I/O (status=%s); draining async writer if active.",
            LogTag.RECORD,
            status,
        )
        backend.abort(status)
        self.rollout_io.pred_length = None
        self.rollout_io.pending_finish_attrs = None
        self.rollout_io.pending_summary = None
        self.rollout_io.time_axis = None

    def merge_save_results(
        self,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """
        Close the output, or merge the in-memory forecast.

        With an open backend, the method drains the writer and finalizes the adaptive
        axis. It writes the pending finish attributes and closes the file. It returns two
        empty dicts.

        Without a backend, the method returns the in-memory forecast. It stacks each leaf
        along the time axis. The values are in the units that the solver recorded them in.

        Returns:
            A tuple of two dicts. The first holds the populations,
            ``mesoscopic["dists"]``. The second holds the observables and every
            top-level mesoscopic leaf that is not a population, such as
            ``time_scale``. The two share a flat key space. Loss code can merge them and
            find a predicted variable by name. Both are empty when a file was written.
        """
        backend = self.backend
        io = self.rollout_io
        if backend is not None and backend.is_open:
            backend.drain()
            self._apply_adaptive_rollout_finalize()
            if io.pending_finish_attrs:
                backend.write_metadata(io.pending_finish_attrs)
            backend.close()
            io.pending_finish_attrs = None
            io.pred_length = None
            io.time_axis = None
            return {}, {}
        self._apply_adaptive_rollout_finalize()
        if self.results is None:
            results_dists = {}
            results_variables = {}
        else:
            self._combine_results(self.results)
            results_dists = self.results.get("mesoscopic", {}).get("dists", {})
            results_variables = {
                **self.results.get("observables", {}),
                **{
                    k: v
                    for k, v in self.results.get("mesoscopic", {}).items()
                    if k != "dists"
                },
            }
        return results_dists, results_variables
