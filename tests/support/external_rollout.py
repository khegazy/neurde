# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A rollout that another solver produced, written into the grouped HDF5 layout.

The tests use it to make the files that a run elsewhere leaves: a porous medium read
from a rollout, a thinned time axis, a moving obstacle. The recorder writes what a
Neurde run holds, step by step, from the solver that is running.
``ExternalRolloutWriter`` writes what a run elsewhere already holds, one frame at a
time. It lays down the same datasets, with the same chunks, fill, compression,
initial-condition group, geometry masks and completion attributes. A reader cannot tell
which wrote the file.

The time axis is the run's own. The temporal grid says how many solver steps the run
took, and the file has one slot per step. A frame recorded after step ``s`` lands in
slot ``s - 1``. Step ``0`` is the initial condition and goes to ``initial_conditions/``.

A run that saved every ``k``-th step has the other slots at the fill value. They cost no
storage, because a chunk is one slot. ``time/time_index`` is finite exactly at the
recorded slots (:func:`~neurde.io.rollout.scan.recorded_time_slots`). The file therefore
states that the data was simulated at a step and then subsampled.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Self

import h5py
import numpy as np
from neurde.config.common.discretization import DiscretizationConfig
from neurde.config.components.io import IOConfig
from neurde.io.rollout.attrs import PHYSICAL_DIMENSION_ATTR
from neurde.io.rollout.backends.hdf5.dataset_creation import (
    create_chunked_dataset,
    h5_chunks_for_time_slab_writes,
)
from neurde.io.rollout.backends.hdf5.geometry import write_recording_geometry
from neurde.io.rollout.backends.hdf5.plugin_compat import configure_blosc2_threads
from neurde.io.rollout.contract import ROLLOUT_HDF5_LIBVER
from neurde.io.rollout.discretization_metadata import write_discretization_attrs
from neurde.io.rollout.geometry_metadata import RecordingGeometry
from neurde.io.rollout.layout import grouped_disk_path, ic_disk_path
from neurde.io.rollout.run_attributes import completion_attributes
from neurde.io.rollout.schema import schema_attrs

type FileAttribute = str | int | float


@dataclass(frozen=True)
class ExternalFrame:
    """
    The state of an external run after one of its solver steps.

    Args:
        time: Physical time of the frame.
        observables: Each observable by name as an array ``(C, *spatial)``.
        obstacles: Each obstacle record by name as a spatial mask ``(*spatial)`` of at
            least two dimensions. The default is empty.
    """

    time: float
    observables: Mapping[str, np.ndarray]
    obstacles: Mapping[str, np.ndarray] = field(default_factory=dict)


class ExternalRolloutWriter:
    """
    The stream of an external run's frames into one grouped rollout file.

    Used as a context manager, the writer finishes the file (completion attributes,
    close) on a clean exit. It marks the file ``failed`` when the block raises. The
    temporal grid of *discretization* sets the number of solver steps, which is the
    length of the time axis of the file.

    Args:
        path: Path of the HDF5 file to create. The writer creates missing parent
            directories.
        discretization: The run's own discretization.
        io: The IO settings. They set the compression of the spatial datasets. ``None``
            selects a default ``IOConfig``.
        attrs: File attributes beyond the contract ones, such as units or the source of
            the data, by name.
        unit_labels: The unit of an observable, by observable key.
        geometry: The fluid, solid and blanked masks, written once. ``None`` writes
            none.

    Attributes:
        time_slots: The number of solver steps, which is the length of the time axis.
        io: The IO settings in use.
        unit_labels: The unit labels by observable key.
        last_step: The highest step written so far.
        closed: Whether the file is closed.
        file: The open h5py file.

    Raises:
        ValueError: If the temporal discretization has no grid, so the run has no step
            count.
    """

    def __init__(
        self,
        path: Path,
        *,
        discretization: DiscretizationConfig,
        io: IOConfig | None = None,
        attrs: Mapping[str, FileAttribute] | None = None,
        unit_labels: Mapping[str, str] | None = None,
        geometry: RecordingGeometry | None = None,
    ) -> None:
        steps = discretization.temporal.grid
        if steps is None:
            raise ValueError("the temporal discretization has no grid: no step count")
        self.time_slots = steps
        self.io = io or IOConfig()
        self.unit_labels = dict(unit_labels or {})
        self.last_step = 0
        self.closed = False
        if self.io.compression == "blosc2":
            configure_blosc2_threads(self.io.blosc2_nthreads)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = h5py.File(path, "w", libver=ROLLOUT_HDF5_LIBVER)
        self.file.attrs.update(schema_attrs())
        write_discretization_attrs(self.file, discretization)
        self.file.attrs[PHYSICAL_DIMENSION_ATTR] = len(
            discretization.spatial.require_grid()
        )
        self.file.attrs.update(attrs or {})
        if geometry is not None:
            write_recording_geometry(self.file, geometry)

    def write_frame(self, step: int, frame: ExternalFrame) -> None:
        """
        Record a frame, the state after a solver step.

        Args:
            step: The solver step of the frame. Step ``0`` is the initial state.
            frame: The state to write.

        Raises:
            ValueError: If *step* is outside the run's steps, or an obstacle record has
                fewer than two dimensions.
        """
        if not 0 <= step <= self.time_slots:
            raise ValueError(
                f"step {step} is outside the run's {self.time_slots} steps (0 is the "
                "initial condition)"
            )
        initial = step == 0

        def disk_path(source: str, key: str) -> str:
            return (
                ic_disk_path(source, key) if initial else grouped_disk_path(source, key)
            )

        for key, value in frame.observables.items():
            self._write_array(
                disk_path("observables", key),
                np.asarray(value)[np.newaxis],
                step,
                units=self.unit_labels.get(key),
            )
        for key, value in frame.obstacles.items():
            mask = np.asarray(value)
            if mask.ndim < 2:
                raise ValueError(
                    f"obstacle {key!r} is {mask.ndim}-D: only a spatial mask of two "
                    "or more dimensions is written (a pose has its own layout)"
                )
            self._write_array(disk_path("obstacles", key), mask, step)
        self._write_series(disk_path("observables", "time"), frame.time, step)
        self._write_series(disk_path("observables", "time_index"), float(step), step)
        self.last_step = max(self.last_step, step)

    def _write_array(
        self, path: str, array: np.ndarray, step: int, *, units: str | None = None
    ) -> None:
        """
        Write an array at the time slot of a step.

        The time axis sits at position 2: after batch and channel for an observable, and
        after the first two spatial axes for a mask. The initial condition has a time
        axis of length one and no chunking.

        Args:
            path: The dataset path.
            array: The values to write.
            step: The solver step. Step ``0`` selects the initial-condition layout.
            units: The unit label to store on a new dataset, or ``None`` for none.
        """
        slots = self.time_slots if step else 1
        if path not in self.file:
            shape = (*array.shape[:2], slots, *array.shape[2:])
            create_chunked_dataset(
                self.file,
                path,
                shape,
                h5_chunks_for_time_slab_writes(shape) if step else None,
                use_fill_value=bool(step),
                io_cfg=self.io if step else None,
            )
            if units is not None:
                self.file[path].attrs["units"] = units
        dataset = self.file[path]
        assert isinstance(dataset, h5py.Dataset)
        dataset[:, :, max(step - 1, 0)] = array

    def _write_series(self, path: str, value: float, step: int) -> None:
        """Write the per-step scalar *value* at the time slot of *step*."""
        if path not in self.file:
            create_chunked_dataset(
                self.file,
                path,
                (self.time_slots if step else 1,),
                h5_chunks_for_time_slab_writes((self.time_slots,)) if step else None,
                use_fill_value=bool(step),
            )
        dataset = self.file[path]
        assert isinstance(dataset, h5py.Dataset)
        dataset[max(step - 1, 0)] = value

    def finish(self) -> None:
        """Stamp the run complete up to the last recorded step, and close the file."""
        if self.closed:
            return
        self.file.attrs.update(
            completion_attributes(
                status="complete",
                completed_steps=self.last_step,
                segment_pred_length=self.time_slots,
                total_pred_length=self.time_slots,
            )
        )
        self.file.close()
        self.closed = True

    def abort(self, status: str = "failed") -> None:
        """
        Close a file whose conversion stopped, marked with *status*.

        Args:
            status: The completion status to stamp.
        """
        if self.closed:
            return
        try:
            self.file.attrs.update(
                completion_attributes(
                    status=status,
                    completed_steps=self.last_step,
                    segment_pred_length=self.time_slots,
                    total_pred_length=self.time_slots,
                )
            )
        finally:
            self.file.close()
            self.closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if exc_type is None:
            self.finish()
        else:
            self.abort()
