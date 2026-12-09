# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The reader of paired (eval-forecast) grouped rollout files.

The file holds ``PairedRolloutReader``, which reads the ``pred`` and ``target`` fields
of a paired forecast file, and ``PairedRolloutMeta``, its file-level metadata.

``neurde.viz.rollout.forecast`` and the viz run-from-config code import it. It stays
apart from ``grouped.py`` because a paired file stores ``pred`` and ``target`` leaves
for each field and shares its horizons in ``time/time_index``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

import numpy as np

from neurde.config.common.boundary_conditions import (
    BoundaryConditions,
    load_boundary_conditions_attr,
)
from neurde.config.common.discretization import DiscretizationConfig
from neurde.config.common.rollout_backends import RolloutBackendOrAuto
from neurde.fields.constants import CatalogPartition
from neurde.io.rollout.attrs import LAYOUT_PROFILE_ATTR
from neurde.io.rollout.layout import (
    PAIRED_SIDES,
    PairedSide,
    paired_disk_path,
    time_disk_path,
)
from neurde.io.rollout.read.fields import (
    discretization_from_handle,
    resolve_time_index,
)
from neurde.io.rollout.read.file import open_rollout_file
from neurde.io.rollout.read.inventory import FieldInventory
from neurde.io.rollout.read.paths import (
    RolloutHandle,
    discover_field_inventory,
    infer_layout_profile,
    list_observable_keys,
    observable_dataset_path,
)


@dataclass(frozen=True)
class PairedRolloutMeta:
    """
    The file-level metadata of a paired forecast rollout.

    Args:
        path: Absolute path of the file.
        backend: ``"hdf5"`` or ``"adios2"``.
        n_times: The number of record steps.
        record_steps: The step index of each record step.
        discretization: The run's discretization, or ``None`` when the file stores none.
        dimension: The spatial rank, or ``None`` when the file stores no discretization.
        contents: The names present in each partition.
        boundary_conditions: The case's boundary conditions, when the file records them.
    """

    path: Path
    backend: RolloutBackendOrAuto
    n_times: int
    record_steps: tuple[int, ...]
    discretization: DiscretizationConfig | None
    dimension: int | None
    contents: FieldInventory
    boundary_conditions: BoundaryConditions | None = None

    def fields(self, source: CatalogPartition = "observables") -> tuple[str, ...]:
        """
        List the names of one partition.

        Args:
            source: The partition.

        Returns:
            The names of the partition.
        """
        return self.contents.fields(source)

    def has(self, field: str, *, source: CatalogPartition = "observables") -> bool:
        """
        Tell whether a partition holds a name.

        Args:
            field: The name to look for.
            source: The partition.

        Returns:
            ``True`` if the partition holds *field*.
        """
        return self.contents.has(field, source=source)


class PairedRolloutReader:
    """
    A reader of paired forecast files written with ``layout_profile=paired``.

    The field leaves are ``observables/<key>/{pred,target}`` with the shape
    ``(B, C, T, *grid)``. The shared horizons live in ``time/time_index``. This reader
    ignores the optional embedded scalars under ``diagnostics/``. Use the file handle or
    ``open_rollout_file`` for them.

    The reader supports HDF5 (``.h5`` and ``.hdf5``) and ADIOS2 BP (``.bp``) through
    :func:`~neurde.io.rollout.read.file.open_rollout_file`. :meth:`open` or a ``with``
    block opens the file.

    Args:
        path: Path of the paired forecast file.
        backend: The IO backend, or ``"auto"`` to infer it from the suffix.
    """

    def __init__(
        self,
        path: Path,
        *,
        backend: RolloutBackendOrAuto = "auto",
    ) -> None:
        self._path = path.expanduser().resolve()
        self._backend = backend
        self._handle: RolloutHandle | None = None
        self._meta: PairedRolloutMeta | None = None

    @classmethod
    def open(
        cls,
        path: Path,
        *,
        backend: RolloutBackendOrAuto = "auto",
    ) -> Self:
        """
        Open a paired forecast file for reading.

        Args:
            path: Path of the paired forecast file.
            backend: The IO backend, or ``"auto"`` to infer it from the suffix.

        Returns:
            The open reader.
        """
        reader = cls(path, backend=backend)
        reader._open()
        return reader

    def _open(self) -> None:
        self._handle = open_rollout_file(self._path, backend=self._backend)
        profile = infer_layout_profile(self._handle)
        if profile != "paired":
            raise ValueError(
                f"{self._path} is not a paired forecast rollout "
                f"(layout_profile={profile!r}). Expected "
                f"{LAYOUT_PROFILE_ATTR}='paired' or "
                "observables/<field>/pred datasets."
            )
        record_steps = self._read_record_steps(self._handle)
        try:
            discretization = discretization_from_handle(self._handle)
        except KeyError:
            discretization = None
        dimension = None
        if discretization is not None:
            dimension = len(discretization.spatial.grid or (1,))
        self._meta = PairedRolloutMeta(
            path=self._path,
            backend=self._handle_backend(),
            n_times=len(record_steps),
            record_steps=tuple(int(s) for s in record_steps),
            discretization=discretization,
            dimension=dimension,
            contents=discover_field_inventory(self._handle),
            boundary_conditions=load_boundary_conditions_attr(self._handle.attrs),
        )

    def _handle_backend(self) -> RolloutBackendOrAuto:
        if self._backend != "auto":
            return self._backend
        from neurde.io.rollout.read.file import infer_rollout_read_backend

        return infer_rollout_read_backend(self._path)

    @staticmethod
    def _read_record_steps(handle: RolloutHandle) -> np.ndarray:
        path = time_disk_path("time_index")
        if path in handle:
            return np.asarray(handle[path][:], dtype=np.int64).reshape(-1)
        # Infer T from the first paired velocity/pred dataset if present.
        for name in list_observable_keys(handle):
            try:
                obs_path = observable_dataset_path(handle, name, side="pred")
            except (KeyError, ValueError):
                continue
            shape = handle[obs_path].shape
            if len(shape) >= 3:
                return np.arange(int(shape[2]), dtype=np.int64)
        raise KeyError(
            f"Paired rollout is missing {path} and has no paired "
            "observable datasets from which to infer T."
        )

    def meta(self) -> PairedRolloutMeta:
        """
        Return the file-level metadata.

        Returns:
            The metadata.

        Raises:
            RuntimeError: If the reader is closed.
        """
        if self._meta is None:
            raise RuntimeError("PairedRolloutReader is closed")
        return self._meta

    def close(self) -> None:
        """Close the file handle and drop the metadata."""
        if self._handle is not None:
            self._handle.close()
        self._handle = None
        self._meta = None

    def __enter__(self) -> Self:
        if self._handle is None:
            self._open()
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def has(
        self,
        field: str,
        *,
        source: CatalogPartition = "observables",
        side: PairedSide | None = None,
    ) -> bool:
        """
        Tell whether the file holds a field.

        Args:
            field: The field name.
            source: The partition of the field.
            side: ``"pred"`` or ``"target"`` to test that leaf. ``None`` tests the field
                itself.

        Returns:
            ``True`` if the field exists. The result is ``False`` when the reader is
            closed.
        """
        if self._handle is None:
            return False
        if side is None:
            return self.meta().has(field, source=source)
        return paired_disk_path(source, field, side) in self._handle

    def read_clock(self, key: Literal["time", "time_convection"]) -> np.ndarray | None:
        """
        Read the ``time/<key>`` clock.

        The clock has one value for each record step.

        Args:
            key: ``"time"`` for the physical elapsed time or ``"time_convection"`` for
                the dimensionless convective time.

        Returns:
            The clock as a float64 array, or ``None`` when the file records none.

        Raises:
            RuntimeError: If the reader is closed.
        """
        if self._handle is None or self._meta is None:
            raise RuntimeError("PairedRolloutReader is closed")
        path = time_disk_path(key)
        if path not in self._handle:
            return None
        return np.asarray(self._handle[path][:], dtype=np.float64).reshape(-1)

    def read_at(
        self,
        field: str,
        time_index: int,
        *,
        side: PairedSide,
        sim: int = 0,
        channel: int | slice = 0,
    ) -> np.ndarray:
        """
        Load a field slab of one side at a record step.

        With ``channel=0``, the slab is ``(*spatial,)``. With ``channel=slice(None)``,
        it keeps the channel axis, ``(C, *spatial)``.

        Args:
            field: The field name.
            time_index: The record-step index. A negative value counts from the end.
            side: ``"pred"`` or ``"target"``.
            sim: The trajectory index in a multi-sim file.
            channel: The channel index, or a slice of the channel axis.

        Returns:
            The slab as a float64 array.

        Raises:
            RuntimeError: If the reader is closed.
            ValueError: If *side* is not ``"pred"`` or ``"target"``.
        """
        if self._handle is None or self._meta is None:
            raise RuntimeError("PairedRolloutReader is closed")
        if side not in PAIRED_SIDES:
            raise ValueError(f"Unknown side {side!r}")
        idx = resolve_time_index(self._meta.n_times, time_index)
        path = observable_dataset_path(self._handle, field, side=side)
        return np.asarray(self._handle[path][sim, channel, idx], dtype=np.float64)
