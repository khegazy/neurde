# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The HDF5 backend of a recorder's rollout recording.

The file holds ``Hdf5Recording``, which creates the datasets of a rollout file and
writes each step into them. It also holds the helper for the unit label of a dataset.

``recording_backend`` loads it by name, and ``hdf5/__init__`` exports it. The queued
writes of a serial run live in ``async_writer.py``, so this file holds the dataset setup
and the synchronous ``save_results`` and ``save_entry``.
"""

from __future__ import annotations

import time
from collections.abc import Container, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import h5py
import torch
import yaml

from neurde.config.common.discretization import DiscretizationConfig
from neurde.config.components.io import IOConfig
from neurde.fields.constants import TIME_KEYS
from neurde.fields.recording import RecordingLeaf, RecordingPayload
from neurde.fields.staging import StagingPool
from neurde.io.rollout.attrs import (
    DISCRETIZATION_ATTR,
    DOMAIN_DECOMPOSITION_ATTR,
    LAST_COMPLETED_STEP_ATTR,
    ROLLOUT_STATUS_ATTR,
    SEGMENT_PRED_LENGTH_ATTR,
)
from neurde.io.rollout.backends.hdf5.async_writer import Hdf5AsyncWriter
from neurde.io.rollout.backends.hdf5.compact import compact_hdf5_file
from neurde.io.rollout.backends.hdf5.compression import (
    blosc2_codec_and_level,
    gzip_level,
)
from neurde.io.rollout.backends.hdf5.dataset_creation import (
    create_chunked_dataset,
    h5_chunks_for_time_slab_writes,
)
from neurde.io.rollout.backends.hdf5.grow import expand_rollout_time_axis
from neurde.io.rollout.backends.hdf5.plugin_compat import configure_blosc2_threads
from neurde.io.rollout.backends.hdf5.trim import (
    rollout_time_axis_length,
    time_axis_index,
    trim_rollout_time_axis,
)
from neurde.io.rollout.backends.recording import RecordingBackend
from neurde.io.rollout.contract import ROLLOUT_HDF5_LIBVER
from neurde.io.rollout.discretization_metadata import load_discretization_from_attrs
from neurde.io.rollout.layout import (
    DISTS_DISK_GROUP,
    SIMULATION_CONFIG_FILE,
    grouped_disk_path,
    ic_disk_path,
    walk_mesoscopic_paths,
)
from neurde.logging.log_tags import LogTag
from neurde.runtime.distributed.collectives import barrier
from neurde.utils.fs import as_path

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.io.gather.recorder import ResultRecorder
    from neurde.io.rollout.geometry_metadata import RecordingGeometry


def write_dataset_unit_label(
    h5file: h5py.File,
    path: str,
    *,
    unit_label: str | None,
    has_units: bool = True,
) -> None:
    """
    Write the ``units`` attribute of a dataset when a label is known.

    If *has_units* is true, the function asserts that a label exists.

    Args:
        h5file: The open rollout file.
        path: The dataset path.
        unit_label: The unit label, or ``None`` for none.
        has_units: Whether the dataset must have a unit label.
    """
    if has_units:
        assert unit_label is not None, (
            f"Variable {path} is expected to have units but does not."
        )
    if unit_label is not None:
        h5file[path].attrs["units"] = unit_label


def _spatial_shape_or_none(val: RecordingLeaf) -> tuple[int, ...] | None:
    """
    Return the shape of a multi-dimensional value, or ``None`` for a scalar series.

    The function reads ``.shape``, so it works for tensors and numpy arrays. A value of
    zero or one dimension has no spatial shape, and the writer treats it as a scalar
    series of shape ``(pred_length,)``.

    Args:
        val: The value to inspect.

    Returns:
        The shape as integers, or ``None``.
    """
    shape = getattr(val, "shape", None)
    if shape is None:
        return None
    try:
        s = tuple(int(x) for x in shape)
    except TypeError:
        return None
    if len(s) <= 1:
        return None
    return s


def _vector_width_or_none(val: RecordingLeaf) -> int | None:
    """
    Return the length of a per-step vector, or ``None`` when the value is not one.

    An obstacle's position is a vector of shape ``(D,)`` at each step. It has no batch,
    channel or spatial axis, so the spatial branch does not take it. The scalar branch
    would fit two numbers in one slot. It has its own shape, ``(pred_length, D)`` on
    disk.

    Args:
        val: The value to inspect.

    Returns:
        The vector length ``D`` when the value is 1-D and longer than one, and ``None``
        otherwise.
    """
    shape = getattr(val, "shape", None)
    if shape is None:
        return None
    try:
        s = tuple(int(x) for x in shape)
    except TypeError:
        return None
    return s[0] if len(s) == 1 and s[0] > 1 else None


def _observable_has_units(context: NeurdeContext, key: str) -> bool:
    """Time series skip per-dataset units unless the context registers a label."""
    if key in TIME_KEYS:
        return context.unit_label(key) is not None
    return True


def _hdf5_compression_summary(io_cfg: IOConfig) -> str:
    """One-line compression description for rollout file prep logging."""
    match io_cfg.compression:
        case None:
            return "compression=off"
        case "blosc2":
            cname, level = blosc2_codec_and_level(io_cfg)
            msg = f"compression=blosc2 blosc2_cname={cname} level={level}"
            if io_cfg.blosc2_filters is not None:
                msg += f" blosc2_filters={io_cfg.blosc2_filters}"
            elif io_cfg.compression_shuffle:
                msg += " shuffle=on"
            return msg
        case "gzip" | "deflate" as method:
            msg = f"compression={method} level={gzip_level(io_cfg)}"
            return f"{msg} shuffle=on" if io_cfg.compression_shuffle else msg
        case method:
            return f"compression={method}"


STAGING_SPARE_SLOTS = 2
"""
The staged snapshots beyond the writer's queue.

They are the snapshot that the writer writes and the snapshot being taken. A full queue
then never leaves the step without a buffer set.
"""


class Hdf5Recording(RecordingBackend):
    """
    A rollout recorded as one HDF5 file with its time axis pre-sized.

    The recording creates the datasets at their full ``pred_length``, or grows them as
    an adaptive run advances. Each step is a slice assignment. A serial run writes on a
    background thread
    (:class:`~neurde.io.rollout.backends.hdf5.async_writer.Hdf5AsyncWriter`).

    Args:
        recorder: The recorder that owns the backend and the rollout it records.

    Attributes:
        name: The backend name, ``"hdf5"``.
        suffix: The file suffix, ``".h5"``.
        resizes_time_axis: ``True``, because the time axis can grow, shrink and compact.
        parallel: Whether the run writes one file collectively through parallel HDF5.
        announcing_dataset_create: Whether the creation of each dataset is logged at the
            info level.
        mpi_comm: The MPI communicator of parallel HDF5, or ``None``.

    Raises:
        RuntimeError: If parallel HDF5 is requested for more than one rank and
            ``mpi4py`` is not available.
    """

    name = "hdf5"
    suffix = ".h5"
    resizes_time_axis = True

    def __init__(self, recorder: ResultRecorder) -> None:
        super().__init__(recorder)
        self._file: h5py.File | None = None
        self.parallel = recorder.io_config.parallel_hdf5
        self.announcing_dataset_create = False
        self.mpi_comm = None
        self._staging: StagingPool | None = None
        if self.parallel and recorder.process_config.world_size > 1:
            try:
                from mpi4py import MPI  # type: ignore[reportMissingImports]
            except ImportError as exc:
                raise RuntimeError(
                    "parallel_hdf5 requested but mpi4py is not available. "
                    "Install mpi4py against an MPI-enabled HDF5 build."
                ) from exc
            self.mpi_comm = MPI.COMM_WORLD
        self._async = Hdf5AsyncWriter(self)

    @property
    def file(self) -> h5py.File:
        """The open rollout file."""
        if self._file is None:
            raise RuntimeError("the HDF5 rollout file is not open")
        return self._file

    @property
    def per_rank_files(self) -> bool:
        """Whether each rank of a domain-decomposed run writes its own file."""
        return not self.parallel

    @property
    def is_open(self) -> bool:
        """Whether the file is open or the async worker still writes."""
        return self._file is not None or self._async.worker_is_alive()

    def async_enabled(self) -> bool:
        """
        Tell whether the recording uses the async writer.

        It applies to serial HDF5 only. Parallel HDF5 uses collective writes and has no
        async mode yet.

        Returns:
            ``True`` if the async writer is enabled.
        """
        return self._async.enabled()

    def async_writer_is_active(self) -> bool:
        """
        Tell whether the main thread enqueues its writes.

        Returns:
            ``True`` if the async writer is on and the main thread enqueues instead of
            writing.
        """
        return self._async.writer_is_active()

    def drain(self) -> None:
        """
        Join the HDF5 async worker.

        This call must run before any main-thread HDF5 change: trim, resize or close.
        """
        if self._file is None:
            return
        if self.async_writer_is_active():
            self.recorder.logger.info(
                "%s Draining HDF5 async writer before rollout finalize…",
                LogTag.RECORD,
            )
        self._async.finish()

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
        Open the rollout file and write its initial state.

        A fresh run creates the file, the datasets and the geometry, and writes the
        initial state. A resumed run reopens the file and writes the checkpoint's state
        at the resume index. The previous job can have computed a step but stopped
        before the async writer flushed it, and that write fills the gap. Otherwise the
        write overwrites a step with equivalent data. If a resume is requested and the
        file does not exist, the method logs a warning and creates a new file. The
        indices 0 to ``resume_completed_sim_steps`` of the new file stay uninitialized.

        Args:
            output_address: Path of the HDF5 file.
            initial: The state to write first, in the units of the case. It is the
                initial state for a fresh run and the checkpoint's state for a resumed
                one.
            attributes: What the file says about the run. The file keeps them as
                attributes of its root group.
            geometry: The solid mask and the overlays that the run starts with.
            obstacles: The geometry of the obstacles of the run, or ``None`` without
                obstacles. Only mesh obstacles add provenance to the file.
            pred_length: The number of time slots of the rollout.
            output_device: The device on which the recorder prepares values before they
                are written.
            save_config: The run's configuration. The master rank of a fresh run writes
                it as YAML to ``save_dir``. ``None`` writes no file.
            save_dir: The directory of the ``SIMULATION_CONFIG_FILE`` file.
            resume_completed_sim_steps: The number of completed steps of the run that a
                resumed run continues, or ``None`` for a fresh run.
        """
        rec = self.recorder
        if resume_completed_sim_steps is not None and as_path(output_address).is_file():
            self._reopen_for_resume(output_address, resume_completed_sim_steps, initial)
            # Write checkpoint state at the resume index.  The previous job
            # may have computed a step but been interrupted before the async
            # writer flushed it (RolloutWalltimeExhaustedError), leaving that
            # index as NaN.  Writing the checkpoint state here fills the gap.
            # In the normal case (step already written) this is a harmless
            # overwrite with equivalent data.
            write_t0 = time.perf_counter()
            self.save_results(
                resume_completed_sim_steps,
                initial.filter_to_device(rec.record_policy, device=output_device),
                pred_length,
                output_device,
            )
            rec.rollout_perf.io_writes_s += time.perf_counter() - write_t0
            return
        if resume_completed_sim_steps is not None:
            rec.logger.warning(
                "%s Resume requested but %s not found. "
                "Creating new file -- indices 0..%d will be uninitialized.",
                LogTag.RECORD,
                output_address,
                resume_completed_sim_steps,
            )
        self._create(
            output_address,
            initial,
            attributes,
            pred_length,
            output_device,
            save_config,
            save_dir,
        )
        self._write_geometry(geometry, obstacles)

    def snapshot(self, payload: RecordingPayload) -> RecordingPayload:
        """
        Copy *payload* into a reusable host buffer set when one is free.

        The buffers follow ``io.staging_depth``. They are pinned, and asynchronous
        copies fill them for tensors on a device. Staging applies when the output device
        is the CPU. A snapshot taken while every buffer set still waits for the writer
        is a plain clone. If staging fails, the method logs a warning and stops staging.

        Args:
            payload: The state to copy.

        Returns:
            The staged copy, or a clone.
        """
        pool = self._staging
        if pool is not None and self.recorder.output_device.type == "cpu":
            slot = pool.acquire()
            if slot is not None:
                try:
                    return payload.staged(slot)
                except RuntimeError as exc:
                    self.recorder.logger.warning(
                        "%s Could not stage snapshots in reusable host buffers "
                        "(%s); copying each one into fresh memory instead.",
                        LogTag.RECORD,
                        exc,
                    )
                    self._staging = None
        return super().snapshot(payload)

    def write_step(
        self,
        index: int,
        payload: RecordingPayload,
        pred_length: int,
        output_device: torch.device,
    ) -> None:
        """
        Write one step's snapshot, through the async queue or at once.

        Args:
            index: The step of the snapshot. The recording writes it to time slot
                ``index - 1``.
            payload: The snapshot, as :meth:`snapshot` returns it.
            pred_length: The number of time slots of the rollout.
            output_device: The device on which the recorder prepares values before they
                are written.
        """
        if self.async_writer_is_active():
            try:
                self._async.enqueue_write(
                    index,
                    payload,
                    pred_length,
                    queue_item_bytes=payload.queue_item_storage_bytes(),
                )
            except BaseException:  # release the staging buffer, then re-raise
                payload.release_staged()
                raise
            return
        try:
            payload.wait_staged()
            self.save_results(index, payload, pred_length, output_device)
        finally:
            payload.release_staged()

    def _begin_writes(self, payload: RecordingPayload) -> None:
        """
        Set up the Blosc2 threads and the staging buffers for the writes.

        Args:
            payload: The first snapshot. The log message about the staging buffers
                reports its size.
        """
        io = self.recorder.io_config
        if io.compression == "blosc2":
            configure_blosc2_threads(io.blosc2_nthreads)
        if io.staging_depth > 0:
            slots = max(2, io.staging_depth) + STAGING_SPARE_SLOTS
            self._staging = StagingPool(slots)
            self.recorder.logger.info(
                "%s snapshots are staged in up to %d reusable host buffer sets "
                "of ~%.1f MiB",
                LogTag.RECORD,
                slots,
                payload.queue_item_storage_bytes() / 1024**2,
            )

    def _create(
        self,
        output_address: str,
        payload: RecordingPayload,
        attributes: Mapping[str, str | int | float],
        pred_length: int,
        output_device: torch.device,
        save_config: dict[str, object] | None,
        save_dir: Path,
    ) -> None:
        rec = self.recorder
        _prep_t0 = time.perf_counter()
        rec.logger.info(f"Saving results to {output_address}")
        if self.parallel and self.mpi_comm is not None:
            self._file = h5py.File(
                output_address,
                "w",
                driver="mpio",
                comm=self.mpi_comm,
                libver=ROLLOUT_HDF5_LIBVER,
            )
        else:
            self._file = h5py.File(output_address, "w", libver=ROLLOUT_HDF5_LIBVER)
        self.file.attrs.update(attributes)

        if save_config is not None and rec.process_config.is_master:
            config_path = as_path(save_dir) / SIMULATION_CONFIG_FILE
            with open(config_path, "w") as file:
                yaml.dump(save_config, file, sort_keys=True)

        if rec.context.layout.enabled:
            self.file.attrs[DOMAIN_DECOMPOSITION_ATTR] = yaml.safe_dump(
                rec.context.layout.to_attr_dict()
            )
        barrier(rec.process_config.world_size)

        rec.logger.info("Creating h5 datasets")
        rec.logger.info("\t%s", _hdf5_compression_summary(rec.io_config))
        self.announcing_dataset_create = True
        # Recording walks one bag per partition. ``mesoscopic`` may itself
        # contain a nested dict (e.g. ``mesoscopic["dists"]``) — that nesting
        # maps to the on-disk hierarchy. Filtering follows the matching
        # allowlist of the recorder's ``record_policy``; ``["all"]`` means
        # "everything found in the source dict".
        save_payload = payload.filter_to_device(rec.record_policy, device=output_device)

        # Pre-create the main rollout datasets at full pred_length size so
        # per-step writes are a fast slice assign rather than a create.
        try:
            for key, val in save_payload.observables.items():
                self.create_dataset(
                    grouped_disk_path("observables", key),
                    val,
                    pred_length,
                    has_units=_observable_has_units(rec.context, key),
                )
            for path, val in walk_mesoscopic_paths(save_payload.mesoscopic):
                # Distributions get ``has_units=True``; non-dist mesoscopic
                # leaves (e.g. ``stability_scale``) skip per-variable units.
                has_units = path.startswith(f"{DISTS_DISK_GROUP}/")
                self.create_dataset(path, val, pred_length, has_units=has_units)
            for source, bag in save_payload.flat_bags():
                for key, val in bag.items():
                    self.create_dataset(
                        grouped_disk_path(source, key), val, pred_length
                    )
        except Exception:  # remove the half-created file, then re-raise
            if self._file is not None:
                try:
                    self.file.close()
                except Exception:  # best-effort close of the file being discarded
                    pass
                self._file = None
                try:
                    as_path(output_address).unlink(missing_ok=True)
                except OSError:
                    pass
            raise
        self.announcing_dataset_create = False

        rec.rollout_perf.io_file_prep_s = time.perf_counter() - _prep_t0
        _w0 = time.perf_counter()
        # IC write: same filtered dicts, but ``save_results(0, ...)`` routes
        # them to the ``initial_conditions/`` group with length-1 time axis.
        # Variables whose value is ``None`` (or nested-dict for ``states``)
        # are silently skipped — "absent ICs are omitted, not stored as NaN".
        self.save_results(
            0,
            save_payload,
            pred_length,
            output_device,
        )
        rec.rollout_perf.io_writes_s += time.perf_counter() - _w0
        self._begin_writes(save_payload)
        self._async.start_if_configured()

    def _reopen_for_resume(
        self,
        output_address: str,
        resume_completed_sim_steps: int,
        payload: RecordingPayload,
    ) -> None:
        """
        Reopen an existing HDF5 file for continued writing (SLURM resume).

        The datasets already exist at full size from the original job. The method skips
        dataset creation, the metadata and the write of the initial state.

        Args:
            output_address: Path of the HDF5 file.
            resume_completed_sim_steps: The number of completed steps of the run that
                the file continues.
            payload: The checkpoint's state. The log message about the staging buffers
                reports its size.

        Raises:
            RuntimeError: If the file holds no datasets.
        """
        rec = self.recorder
        _prep_t0 = time.perf_counter()
        rec.logger.info(
            "Reopening %s for resume (completed=%d steps)",
            output_address,
            resume_completed_sim_steps,
        )
        if self.parallel and self.mpi_comm is not None:
            self._file = h5py.File(
                output_address,
                "a",
                driver="mpio",
                comm=self.mpi_comm,
                libver=ROLLOUT_HDF5_LIBVER,
            )
        else:
            self._file = h5py.File(output_address, "a", libver=ROLLOUT_HDF5_LIBVER)

        existing_keys = list(self.file.keys())
        if not existing_keys:
            raise RuntimeError(
                f"Reopened {output_address} for resume but found no datasets."
            )
        rec.logger.info(
            "Reopened HDF5 with %d existing datasets",
            len(existing_keys),
        )

        barrier(rec.process_config.world_size)

        rec.rollout_perf.io_file_prep_s = time.perf_counter() - _prep_t0
        self._begin_writes(payload)
        self._async.start_if_configured()

    def save_results(
        self,
        index: int,
        payload: RecordingPayload,
        pred_length: int,
        output_device: torch.device,
    ) -> None:
        """
        Write one step's values to the file.

        Step 0 goes to the ``initial_conditions/`` group. A later step goes to time slot
        ``index - 1`` of each dataset, and an adaptive run grows the time axis first.

        Args:
            index: The step of the snapshot. Step 0 is the initial state.
            payload: The snapshot to write.
            pred_length: The number of time slots of the rollout.
            output_device: The device on which the recorder prepares values before they
                are written.
        """
        rec = self.recorder
        if index == 0:
            self._save_initial_conditions(payload, output_device)
            return

        file_index = index - 1
        if file_index >= 0 and rec.rollout_io.time_axis_expandable:
            expand_rollout_time_axis(self.file, file_index + 1)
        file_keys = list(self.file.keys())
        if payload.observables:
            for key, var in payload.observables.items():
                self.save_entry(
                    grouped_disk_path("observables", key),
                    var,
                    file_index,
                    file_keys,
                    pred_length,
                    output_device,
                    has_units=_observable_has_units(rec.context, key),
                )
        if payload.mesoscopic:
            for path, val in walk_mesoscopic_paths(payload.mesoscopic):
                # Distributions land under ``mesoscopic/dists/`` and carry
                # per-variable units; everything else under ``mesoscopic/``
                # is treated as a derived scalar without units.
                has_units = path.startswith(f"{DISTS_DISK_GROUP}/")
                self.save_entry(
                    path,
                    val,
                    file_index,
                    file_keys,
                    pred_length,
                    output_device,
                    has_units=has_units,
                )
        for source, bag in payload.flat_bags():
            for key, var in bag.items():
                if var is None or isinstance(var, dict):
                    continue
                self.save_entry(
                    grouped_disk_path(source, key),
                    var,
                    file_index,
                    file_keys,
                    pred_length,
                    output_device,
                )

    def _save_initial_conditions(
        self,
        payload: RecordingPayload,
        output_device: torch.device,
    ) -> None:
        """
        Write the initial-condition values to ``initial_conditions/<group>/<key>``.

        Each initial-condition dataset has a time axis of length 1, or is a 1-D array of
        length 1 for a scalar. A variable whose initial value is ``None`` is skipped.
        The file omits an absent initial condition and does not store NaN. The method
        walks ``mesoscopic`` recursively, so a nested ``mesoscopic["dists"]`` reaches
        ``initial_conditions/mesoscopic/dists/<key>``.

        Args:
            payload: The snapshot that holds the initial state.
            output_device: The device on which the recorder prepares values before they
                are written.
        """
        if payload.observables:
            for key, val in payload.observables.items():
                ic_path = ic_disk_path("observables", key)
                self._write_initial_condition_entry(
                    ic_path, val, output_device, has_units=False
                )
        if payload.mesoscopic:
            for path, val in walk_mesoscopic_paths(payload.mesoscopic):
                ic_path = f"initial_conditions/{path}"
                has_units = path.startswith(f"{DISTS_DISK_GROUP}/")
                self._write_initial_condition_entry(
                    ic_path, val, output_device, has_units=has_units
                )
        for source, bag in payload.flat_bags():
            for key, val in bag.items():
                if val is None or isinstance(val, dict):
                    continue
                self._write_initial_condition_entry(
                    ic_disk_path(source, key), val, output_device, has_units=False
                )
        # Force any pending writes through; resume relies on IC datasets
        # being on disk before the async writer is brought up.
        try:
            self.file.flush()
        except (AttributeError, TypeError):
            pass

    def _write_initial_condition_entry(
        self,
        path: str,
        value: RecordingLeaf,
        output_device: torch.device,
        *,
        has_units: bool,
    ) -> None:
        """
        Create the initial-condition dataset at *path* when missing, then write *value*.

        A spatial tensor gets the shape ``(B, C, 1, *spatial)``. Any other value becomes
        a 1-D dataset of length 1. The single time axis position keeps the layout
        congruent with ``time/time`` and ``time/time_index`` and with the time axis at
        position 2 of the main datasets.

        Args:
            path: The dataset path.
            value: The value to write.
            output_device: The device on which the recorder prepares values before they
                are written.
            has_units: Whether the dataset must have a unit label.
        """
        rec = self.recorder
        prepared = rec.prepare_entry_value(value, output_device)
        if prepared is None:
            return
        is_master = (not self.parallel) or rec.process_config.is_master
        # Spatial detection works for torch.Tensor and np.ndarray: anything
        # with multi-dim ``.shape`` lays out under the (B, C, T, *spatial)
        # convention; everything else is a length-1 scalar series.
        spatial_shape = _spatial_shape_or_none(prepared)
        if path not in self.file:
            if spatial_shape is not None:
                shape = list(spatial_shape)
                if self.is_spatial_local_shape(shape):
                    shape[-len(rec.context.layout.local_grid) :] = list(
                        rec.context.layout.global_grid
                    )
                shape.insert(2, 1)
            else:
                width = _vector_width_or_none(prepared)
                shape = [1] if width is None else [1, width]
            create_chunked_dataset(
                self.file,
                path,
                tuple(shape),
                None,
            )
            write_dataset_unit_label(
                self.file,
                path,
                unit_label=rec.context.unit_label(path.rsplit("/", 1)[-1]),
                has_units=has_units,
            )
        if spatial_shape is not None:
            # DD path is tensor-only today; fall back to the global-write
            # branch for non-tensor multi-dim arrays.
            is_local_tensor = isinstance(
                prepared, torch.Tensor
            ) and self.is_spatial_local_tensor(prepared)
            if is_local_tensor:
                spatial_slice = rec.context.layout.spatial_slice
                self.file[path][(slice(None), slice(None), 0, *spatial_slice)] = (
                    prepared
                )
            elif is_master:
                self.file[path][:, :, 0] = prepared
        elif is_master:
            if _vector_width_or_none(prepared) is not None:
                self.file[path][0, :] = prepared
            else:
                self.file[path][0] = prepared

    def save_entry(
        self,
        key: str,
        value: RecordingLeaf,
        index: int,
        file_keys: Container[str],
        pred_length: int,
        output_device: torch.device,
        has_units: bool = True,
    ) -> None:
        """
        Write one value of a step, and create its dataset when it is missing.

        A multi-dimensional value follows the ``(B, C, T, *spatial)`` layout. A scalar
        or a 1-D value is one entry per step. Under domain decomposition, a tensor of
        the local grid goes to the hyperslab of this rank. In parallel HDF5, only the
        master rank writes the other values.

        Args:
            key: The dataset path.
            value: The value to write.
            index: The time slot, counted from 0.
            file_keys: The root-level keys of the file when the step began. A nested
                path is not among them, so the method also asks the file.
            pred_length: The number of time slots of the rollout.
            output_device: The device on which the recorder prepares values before they
                are written.
            has_units: Whether the dataset must have a unit label.
        """
        rec = self.recorder
        value = rec.prepare_entry_value(value, output_device)
        if value is None:
            return
        # ``file_keys`` is a root-level snapshot and won't contain nested
        # paths like ``mesoscopic/time_scale``. Fall back to h5py's
        # native (path-aware) lookup so we don't re-enter the
        # create_dataset branch on every step for grouped keys.
        if key not in file_keys and key not in self.file:
            self.create_dataset(key, value, pred_length, has_units=has_units)
        # Multi-dim values (torch.Tensor or np.ndarray) lay out along the
        # (B, C, T, *spatial) convention; scalars / 1-D values are written
        # as a single per-step entry.
        spatial_shape = _spatial_shape_or_none(value)
        is_master = (not self.parallel) or rec.process_config.is_master
        if spatial_shape is not None:
            is_local_tensor = isinstance(
                value, torch.Tensor
            ) and self.is_spatial_local_tensor(value)
            if is_local_tensor:
                spatial_slice = rec.context.layout.spatial_slice
                self.file[key][(slice(None), slice(None), index, *spatial_slice)] = (
                    value
                )
            elif self.parallel and not rec.process_config.is_master:
                return
            else:
                self.file[key][:, :, index] = value
        elif is_master:
            if _vector_width_or_none(value) is not None:
                self.file[key][index, :] = value
            else:
                self.file[key][index] = value

    def create_dataset(
        self, key: str, val: RecordingLeaf, pred_length: int, has_units: bool = True
    ) -> None:
        """
        Create the dataset of a value at its full time length, with its unit label.

        A spatial value of shape ``(B, C, *spatial)`` gets the shape
        ``(B, C, pred_length, *spatial)`` on the global grid. A scalar gets
        ``(pred_length,)`` and a per-step vector of length ``D`` gets
        ``(pred_length, D)``. With an expandable time axis, the dataset starts with one
        slot and grows.

        The time axis has exactly ``pred_length`` slots, because the initial state lives
        in the ``initial_conditions/`` group.

        Args:
            key: The dataset path.
            val: The first value of the dataset. It sets the shape.
            pred_length: The number of time slots of the rollout.
            has_units: Whether the dataset must have a unit label.
        """
        rec = self.recorder
        # Time-axis length is exactly ``pred_length``; the IC slot lives in
        # the ``initial_conditions/`` group, so no ``+1`` inflation here.
        # Spatial detection is type-agnostic: torch.Tensor and np.ndarray
        # both expose ``.shape``, so multi-dim values of either type lay
        # out under (B, C, T, *spatial); scalars become 1-D series.
        spatial_shape = _spatial_shape_or_none(val)
        if spatial_shape is not None:
            shape = list(spatial_shape)
            if self.is_spatial_local_shape(shape):
                shape[-len(rec.context.layout.local_grid) :] = list(
                    rec.context.layout.global_grid
                )
            shape.insert(2, pred_length)
        else:
            width = _vector_width_or_none(val)
            shape = (pred_length,) if width is None else (pred_length, width)
        shape_t = tuple(shape)
        io_cfg = rec.io_config
        use_fill_value = io_cfg.use_fill_value
        chunks = h5_chunks_for_time_slab_writes(shape_t, rec.context.layout)
        chunk_msg = f" chunks={chunks}" if chunks is not None else " chunks=auto"
        announce = self.announcing_dataset_create
        compression_msg = (
            ""
            if announce or io_cfg.compression is None
            else f" {_hdf5_compression_summary(io_cfg)}"
        )
        log = rec.logger.info if announce else rec.logger.debug
        expandable = rec.rollout_io.time_axis_expandable
        create_shape = shape_t
        if expandable and pred_length > 1:
            axis = time_axis_index(shape_t)
            if axis is not None and shape_t[axis] > 1:
                shape_list = list(shape_t)
                shape_list[axis] = 1
                create_shape = tuple(shape_list)
        if create_shape != shape_t:
            log(
                f"\t{key} : {shape_t}{chunk_msg}{compression_msg} "
                f"(expandable create shape={create_shape})"
            )
        else:
            log(f"\t{key} : {shape_t}{chunk_msg}{compression_msg}")
        if key not in self.file:
            create_chunked_dataset(
                self.file,
                key,
                create_shape,
                chunks,
                use_fill_value=use_fill_value,
                io_cfg=io_cfg,
                expandable_time_axis=expandable,
            )
        write_dataset_unit_label(
            self.file,
            key,
            unit_label=rec.context.unit_label(key.rsplit("/", 1)[-1]),
            has_units=has_units,
        )

    def time_axis_length(self) -> int | None:
        """
        Return the time-axis length of the first rollout dataset.

        Returns:
            The length in slots, or ``None`` when the file is closed or has no such
            dataset.
        """
        return None if self._file is None else rollout_time_axis_length(self.file)

    def expand_time_axis(self, new_time_length: int) -> int:
        """
        Grow the time axis to *new_time_length* slots.

        The method drains the async writer first. It does nothing when the file is
        closed or the axis is long enough.

        Args:
            new_time_length: The new length of the time axis, in slots.

        Returns:
            The number of datasets grown.
        """
        rec = self.recorder
        if self._file is None:
            return 0
        old = self.time_axis_length()
        if old is None:
            old = rec.rollout_io.pred_length or 0
        if new_time_length <= old:
            return 0
        if self.async_writer_is_active():
            self._async.drain_before_resize()
        expanded = expand_rollout_time_axis(self.file, new_time_length)
        rec.rollout_io.pred_length = new_time_length
        rec.logger.info(
            "%s expanded HDF5 rollout time axis %d -> %d (%d datasets)",
            LogTag.RECORD,
            old,
            new_time_length,
            expanded,
        )
        return expanded

    def is_spatial_local_shape(self, shape: tuple[int, ...] | list[int]) -> bool:
        """
        Tell whether a shape ends in the rank-local grid of a decomposed run.

        Args:
            shape: The shape to test.

        Returns:
            ``True`` if domain decomposition is enabled and the last axes equal the
            local grid.
        """
        domain = self.recorder.context.layout
        if not domain.enabled:
            return False
        local_grid = tuple(domain.local_grid)
        if len(shape) < len(local_grid):
            return False
        return tuple(shape[-len(local_grid) :]) == local_grid

    def is_spatial_local_tensor(self, value: torch.Tensor) -> bool:
        """
        Tell whether a tensor has the rank-local grid shape of a decomposed run.

        Args:
            value: The tensor to test.

        Returns:
            ``True`` if :meth:`is_spatial_local_shape` is true for its shape.
        """
        return self.is_spatial_local_shape(tuple(value.shape))

    def estimated_drain_seconds(self) -> float:
        """
        Estimate the time to drain the async queue.

        Returns:
            The time in seconds, ``0.0`` when no worker runs.
        """
        return self._async.estimated_drain_seconds()

    def trim_time_axis(self, new_time_length: int) -> int:
        """
        Shrink the rollout datasets to *new_time_length* time slots.

        The method follows
        :func:`~neurde.io.rollout.backends.hdf5.trim.trim_rollout_time_axis`.

        Args:
            new_time_length: The new length of the time axis, in slots.

        Returns:
            The number of datasets trimmed. The result is 0 when the file is closed.
        """
        if self._file is None:
            return 0
        return trim_rollout_time_axis(
            self.file, new_time_length, log=self.recorder.logger.info
        )

    def compact(self) -> None:
        """
        Rewrite the open rollout file so its size on disk matches its logical shapes.

        The method closes the file, compacts it and reopens it in append mode. It does
        nothing when the file is closed or has no output path.
        """
        rec = self.recorder
        path = rec.rollout_io.output_path
        if self._file is None or path is None:
            return
        self.file.close()
        self._file = None
        compact_hdf5_file(as_path(path), log=rec.logger.info)
        self._file = h5py.File(path, "a", libver=ROLLOUT_HDF5_LIBVER)

    def write_metadata(self, metadata: Mapping[str, object]) -> None:
        """
        Stamp file-level metadata as file attributes.

        Args:
            metadata: The attribute values by attribute name.
        """
        if self._file is not None:
            self.file.attrs.update(metadata)

    def discretization(self) -> DiscretizationConfig | None:
        """
        Return the discretization stored in the file attributes.

        Returns:
            The discretization, or ``None`` when the file is closed or holds none.
        """
        if self._file is None or DISCRETIZATION_ATTR not in self.file.attrs:
            return None
        return load_discretization_from_attrs(self.file)

    def _write_geometry(
        self, geometry: RecordingGeometry, obstacles: Sequence[Any] | None
    ) -> None:
        """
        Persist the masks, the overlays and the mesh provenance.

        The master rank writes them.

        Args:
            geometry: The solid mask and the overlays of the run.
            obstacles: The geometry of the obstacles of the run, or ``None`` without
                obstacles.
        """
        rec = self.recorder
        if not rec.process_config.is_master or self._file is None:
            return
        from neurde.io.rollout.backends.hdf5.geometry import write_geometry_group

        n_mesh = write_geometry_group(
            self.file,
            obstacles,
            recording_geometry=geometry,
        )
        rec.logger.info(
            "%s wrote /geometry/masks + %d overlay(s)%s",
            LogTag.RECORD,
            len(geometry.overlays),
            f"; {n_mesh} Mesh group(s)" if n_mesh else "",
        )

    def record_geometry(self, slot: int, recording_geometry: RecordingGeometry) -> None:
        """
        Add a change to ``geometry/history``: the geometry from time slot *slot* on.

        Only the master rank writes.

        Args:
            slot: The time slot of the first frame that has this geometry.
            recording_geometry: The new masks and overlays.
        """
        if not self.recorder.process_config.is_master or self._file is None:
            return
        from neurde.io.rollout.backends.hdf5.geometry import append_geometry_change

        append_geometry_change(self.file, slot, recording_geometry)

    def write_viz_sidecar(self) -> None:
        """
        Write the ParaView VTKHDF view tree beside the finished rollout.

        Only the master rank writes. A failure is logged and does not fail the run.
        """
        rec = self.recorder
        if not rec.process_config.is_master:
            return
        from neurde.io.rollout.contract import PARAVIEW_VTKHDF_ROLLOUT_NAME
        from neurde.io.rollout.viz.vtkhdf_sidecar import (
            RolloutVtkHdfSidecarWriter,
            vtkhdf_sidecar_config_from_io,
        )

        sidecar_cfg = vtkhdf_sidecar_config_from_io(rec.io_config)
        path = rec.rollout_io.output_path
        if sidecar_cfg is None or not path:
            return
        try:
            out = RolloutVtkHdfSidecarWriter().write_for_rollout(
                Path(path), config=sidecar_cfg
            )
            if out is None:
                rec.logger.info(
                    "Skipped ParaView VTKHDF sidecar for interrupted rollout: %s",
                    path,
                )
                return
            link = Path(path).resolve().with_name(PARAVIEW_VTKHDF_ROLLOUT_NAME)
            rec.logger.info(
                "Wrote ParaView VTKHDF view tree: %s (hardlink: %s)", out, link
            )
        except (
            Exception
        ) as exc:  # the sidecar is an optional view; log, never fail the run
            rec.logger.warning(
                "Could not write VTKHDF sidecar for %s: %s",
                path,
                exc,
                exc_info=True,
            )

    def close(self) -> None:
        """
        Join the async writer, then close the file after a barrier.

        The method also releases the staging buffers.
        """
        rec = self.recorder
        close_t0 = time.perf_counter()
        self._async.finish()
        self._staging = None
        if self._file is None:
            return
        barrier(rec.process_config.world_size)
        self.file.close()
        self._file = None
        rec.rollout_perf.io_close_s = time.perf_counter() - close_t0

    def abort(self, status: str) -> None:
        """
        Close the file of a rollout that failed or was interrupted.

        The method stamps the status, the last completed step and the segment length as
        file attributes. It drains the async writer. It logs a failure of any of these
        steps and goes on.

        Args:
            status: The rollout status, stamped as ``neurde_rollout_status``.
        """
        rec = self.recorder
        if self._file is not None:
            try:
                io = rec.rollout_io
                attrs: dict[str, object] = {
                    ROLLOUT_STATUS_ATTR: status,
                    LAST_COMPLETED_STEP_ATTR: io.global_step_index(
                        io.last_recorded_sim_step
                    ),
                }
                if io.pred_length is not None:
                    attrs[SEGMENT_PRED_LENGTH_ATTR] = io.pred_length
                self.write_metadata(attrs)
            except Exception as exc:  # abort is cleanup of a failed rollout: log, go on
                rec.logger.warning(
                    "%s Could not write rollout abort attrs: %s", LogTag.RECORD, exc
                )
        try:
            self.drain()
        except Exception as exc:  # abort is cleanup of a failed rollout: log, go on
            rec.logger.warning(
                "%s HDF5 async drain on abort failed: %s", LogTag.RECORD, exc
            )
        try:
            self.close()
        except Exception as exc:  # abort is cleanup of a failed rollout: log, go on
            rec.logger.warning("%s HDF5 writer abort failed: %s", LogTag.RECORD, exc)
        self._file = None
