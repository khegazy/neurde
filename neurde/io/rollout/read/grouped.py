# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The backend-agnostic reader of a grouped rollout, with slab-based time access.

The file holds ``GroupedRolloutReader``, which reads one saved time of a field from an
HDF5 or BP rollout, ``GroupedRolloutMeta``, the file-level metadata it caches, and
``StoredArray``, the shape and type of one array of the file.

``neurde.public``, ``neurde.obstacles.geometry`` and ``neurde.context.porous_medium``
import the reader. It stays apart from ``paired.py`` because a paired forecast file has
another layout and another metadata shape. The helpers it builds on live in ``bp.py``,
``fields.py`` and ``paths.py``.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import h5py
import numpy as np

from neurde.config.common.discretization import DiscretizationConfig
from neurde.config.common.rollout_backends import (
    RolloutBackendOrAuto,
    require_readable_rollout_backend,
)
from neurde.fields.constants import CatalogPartition
from neurde.io.rollout.attrs import DISCRETIZATION_ATTR, PHYSICAL_DIMENSION_ATTR
from neurde.io.rollout.discretization_metadata import discretization_from_attr_text
from neurde.io.rollout.geometry_metadata import MASK_NAMES, GeometryHistory
from neurde.io.rollout.lattice_metadata import (
    LATTICE_ATTR,
    REFERENCE_SOUND_SPEED_ATTR,
    lattice_config_from_attrs,
    reference_sound_speed_from_attrs,
)
from neurde.io.rollout.layout import (
    ic_disk_path,
    time_disk_path,
)
from neurde.io.rollout.read.bp import (
    count_bp_data_steps,
    extract_slab_from_bp_payload,
    extract_vector_slab_from_bp_payload,
    read_bp_merged_attributes,
    read_bp_step,
)
from neurde.io.rollout.read.fields import (
    discretization_from_handle,
    extract_slab_from_handle,
    extract_vector_slab_from_handle,
    read_time_values_from_handle,
    resolve_time_index,
)
from neurde.io.rollout.read.file import (
    infer_rollout_read_backend,
    open_rollout_file,
)
from neurde.io.rollout.read.inventory import FieldInventory
from neurde.io.rollout.read.paths import (
    discover_field_inventory,
    discover_field_inventory_from_paths,
    grouped_dataset_path,
)
from neurde.io.rollout.read.reference import ReferenceAttrs, parse_reference_attrs
from neurde.io.rollout.scan import (
    allocated_time_slots,
    recorded_time_slots,
    resolve_first_observable_path,
)
from neurde.utils.fs import PathLike, resolve_user_path


@dataclass(frozen=True)
class StoredArray:
    """
    The shape and the type of one array of a rollout file.

    Args:
        shape: The shape on disk, with the batch, channel and time axes.
        dtype: The type of the elements.
    """

    shape: tuple[int, ...]
    dtype: np.dtype[Any]

    @property
    def nbytes(self) -> int:
        """The size of the array in bytes, before compression."""
        return int(np.prod(self.shape, dtype=np.int64)) * self.dtype.itemsize


@dataclass(frozen=True)
class GroupedRolloutMeta:
    """
    The cached file-level metadata of :meth:`GroupedRolloutReader.meta`.

    Args:
        path: Absolute path of the ``.h5`` file or the ADIOS2 ``.bp`` directory.
        backend: ``"hdf5"`` or ``"adios2"`` after the auto-detect.
        dimension: The number of axes a viewer draws, 1, 2 or 3: the physics dimension of
            the file, or the rank of its grid when that is lower.
        n_times: The number of time slots on the main datasets, without the initial
            condition. For HDF5 it is the allocated length, which includes slots of
            unrecorded frames. For BP it is the number of frames.
        discretization: The spatial and temporal grid, rebuilt from the file attributes.
        contents: The names present under each source of the file.
        reference: The case and analytic-reference attributes. They are always set, and
            they are empty or NaN when the writer did not stamp them.
        lattice: The stamped lattice configuration (``type``, ``shifts`` and others), or
            ``None`` when the file has no lattice attribute or it cannot be parsed.
        reference_sound_speed: The geometric lattice sound speed stamped at simulate
            time, or ``None`` when absent or unparsable.
    """

    path: Path
    backend: RolloutBackendOrAuto
    dimension: int
    n_times: int
    discretization: DiscretizationConfig
    contents: FieldInventory
    reference: ReferenceAttrs
    lattice: dict[str, Any] | None = None
    reference_sound_speed: float | None = None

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

    def require_reference_sound_speed(self) -> float:
        """
        Return the geometric sound speed ``c_s`` for the diagnostics.

        Returns:
            The reference sound speed.

        Raises:
            KeyError: If the rollout lacks the attribute.
        """
        if self.reference_sound_speed is None:
            raise KeyError(
                f"Rollout {self.path} is missing required attr "
                f"{REFERENCE_SOUND_SPEED_ATTR!r}. Re-simulate with a current "
                "neurde build (lattice metadata is stamped at file open)."
            )
        return self.reference_sound_speed


class GroupedRolloutReader:
    """
    A reader of a grouped rollout (``.h5`` or ADIOS2 ``.bp``), one saved time at a time.

    Typical use::

        from neurde.io.rollout import GroupedRolloutReader

        with GroupedRolloutReader.open("rollout.h5") as reader:
            rho = reader.read_slab("density", -1)
            ux = reader.read_slab("velocity", -1, channel=0)
            alpha = reader.read_slab(
                "stability_scale", 100, source="mesoscopic"
            )
            F = reader.read_slab("F", 100, source="dists")

    Fields live in sources that match the on-disk groups. The common ones are:

    - ``"observables"`` (default): observables such as ``density``, ``velocity``,
      ``temperature`` and ``vorticity``.
    - ``"mesoscopic"``: non-population LBM scalars, such as ``stability_scale``.
    - ``"dists"``: populations such as ``F`` and ``Feq``, under ``mesoscopic/dists/``.

    :meth:`read_slab` returns a float64 array of spatial shape only. Vector observables
    keep a channel axis on disk, and ``channel`` (0-based) picks a component.
    ``time_index`` is 0-based among the saved steps and accepts Python negatives, so
    ``-1`` is the last saved step. The initial condition is not on this axis.
    :meth:`read_initial_condition` reads it, and :meth:`datasets` lists every array of
    the file.

    The HDF5 reader keeps one h5py handle open for random slicing of the time axis. The
    ADIOS2 reader reads one step at a time.

    Args:
        path: Path of the rollout file.
        backend: The IO backend, or ``"auto"`` to infer it from the suffix. The reader
            reads ``hdf5`` and ``adios2``. A plugin backend is refused by name.

    Raises:
        ValueError: If the backend is not ``hdf5`` or ``adios2``, or ``"auto"`` finds
            no backend in the suffix.
    """

    def __init__(
        self,
        path: PathLike,
        *,
        backend: RolloutBackendOrAuto = "auto",
    ) -> None:
        self._path = resolve_user_path(path)
        self._backend: RolloutBackendOrAuto = require_readable_rollout_backend(
            infer_rollout_read_backend(self._path) if backend == "auto" else backend
        )
        self._handle: h5py.File | None = None
        self._meta: GroupedRolloutMeta | None = None
        # HDF5: keep one h5py handle for random time-axis slicing. ADIOS2 BP is
        # read step-at-a-time via read_bp_step (see read_slab / meta); we do not
        # call open_rollout_file(..., backend="adios2") here because that eagerly
        # materializes the whole stream into InMemoryRolloutFile.
        if self._backend == "hdf5":
            self._handle = open_rollout_file(self._path, backend="hdf5")

    @classmethod
    def open(
        cls,
        path: PathLike,
        *,
        backend: RolloutBackendOrAuto = "auto",
    ) -> Self:
        """
        Open a rollout for reading.

        The method does the same as the constructor. Prefer it as a context manager.

        Args:
            path: Path of the rollout file.
            backend: The IO backend, or ``"auto"`` to infer it from the suffix.

        Returns:
            The reader.
        """
        return cls(path, backend=backend)

    def close(self) -> None:
        """Close the HDF5 handle, if the reader holds one."""
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def meta(self) -> GroupedRolloutMeta:
        """
        Return the grid, step count, field inventory and reference attributes.

        The reader caches the result.

        Returns:
            The file-level metadata.

        Raises:
            ValueError: If an HDF5 file holds no grouped observable.
        """
        if self._meta is not None:
            return self._meta
        if self._backend == "hdf5":
            assert self._handle is not None
            handle = self._handle
            disc = discretization_from_handle(handle)
            reference = parse_reference_attrs(handle.attrs)
            file_attrs = handle.attrs
            if resolve_first_observable_path(handle) is None:
                raise ValueError(f"Not a grouped rollout file: {self._path}")
            n_times = allocated_time_slots(handle)
            contents = discover_field_inventory(handle)
        else:
            payload, _ = read_bp_step(str(self._path), 0)
            attrs = read_bp_merged_attributes(str(self._path))
            file_attrs = attrs
            disc = discretization_from_attr_text(attrs[DISCRETIZATION_ATTR])
            n_times = count_bp_data_steps(str(self._path))
            reference = parse_reference_attrs(attrs)
            contents = discover_field_inventory_from_paths(payload)

        if PHYSICAL_DIMENSION_ATTR not in file_attrs:
            raise ValueError(
                f"{self._path} carries no {PHYSICAL_DIMENSION_ATTR!r} attribute; "
                "re-record it."
            )
        dim = min(
            int(file_attrs[PHYSICAL_DIMENSION_ATTR]), len(disc.spatial.require_grid())
        )
        lattice_cfg = None
        ref_cs = None
        if LATTICE_ATTR in file_attrs:
            try:
                lattice_cfg = lattice_config_from_attrs(file_attrs)
            except (KeyError, ValueError, json.JSONDecodeError):
                lattice_cfg = None
        if REFERENCE_SOUND_SPEED_ATTR in file_attrs:
            try:
                ref_cs = reference_sound_speed_from_attrs(file_attrs)
            except (KeyError, TypeError, ValueError):
                ref_cs = None

        self._meta = GroupedRolloutMeta(
            path=self._path,
            backend=self._backend,
            dimension=dim,
            n_times=n_times,
            discretization=disc,
            contents=contents,
            reference=reference,
            lattice=lattice_cfg,
            reference_sound_speed=ref_cs,
        )
        return self._meta

    def datasets(self) -> dict[str, StoredArray]:
        """
        List every array of the file with its shape and type.

        The keys are the disk paths, such as ``observables/density`` and
        ``initial_conditions/mesoscopic/dists/F``, in the order of the file.

        Returns:
            The shape and the type of each array, by disk path.

        Raises:
            NotImplementedError: If the file is an ADIOS2 rollout, which has no arrays to
                list before a step is read.
        """
        if self._backend != "hdf5":
            raise NotImplementedError(
                "datasets() reads an HDF5 rollout; an ADIOS2 rollout holds one step "
                "for each frame."
            )
        assert self._handle is not None
        found: dict[str, StoredArray] = {}

        def visit(name: str, node: h5py.Group | h5py.Dataset) -> None:
            if isinstance(node, h5py.Dataset):
                found[name] = StoredArray(shape=node.shape, dtype=node.dtype)

        self._handle.visititems(visit)
        return found

    def read_initial_condition(
        self, field: str, *, source: str = "observables"
    ) -> np.ndarray:
        """
        Read the state that the run started from, for one field.

        The writer stores the initial condition under ``initial_conditions/``, with the
        axes of the main arrays and a time axis of length 1. A field that the run did
        not record has no initial condition. A *source* that is not a catalog partition
        raises a ``ValueError``.

        Args:
            field: The dataset name inside *source*, such as ``"density"`` or ``"F"``.
            source: The group to read from: ``"observables"`` (default),
                ``"mesoscopic"`` or ``"dists"``.

        Returns:
            The array as stored, with shape ``(batch, channel, 1, *spatial)``.

        Raises:
            NotImplementedError: If the file is an ADIOS2 rollout, which stores no
                initial condition.
            KeyError: If the file holds no initial condition for *field* in *source*.
        """
        if self._backend != "hdf5":
            raise NotImplementedError(
                "read_initial_condition() reads an HDF5 rollout; an ADIOS2 rollout "
                "stores no initial condition."
            )
        assert self._handle is not None
        path = ic_disk_path(source, field)
        if path not in self._handle:
            raise KeyError(f"{self._path} holds no {path!r}.")
        return np.asarray(self._handle[path][...])

    def read_geometry_mask(self, name: str = "solid") -> np.ndarray:
        """
        Read one classification mask of ``geometry/masks``, as the run starts with it.

        Unlike :meth:`read_geometry_history`, this method needs no overlays. It reads
        the geometry of a file into which the data of another solver was converted.

        Args:
            name: The mask name: ``fluid``, ``solid`` or ``blanked``.

        Returns:
            The mask as a uint8 array of the spatial grid.

        Raises:
            ValueError: If *name* is not a mask name.
        """
        if name not in MASK_NAMES:
            raise ValueError(f"unknown geometry mask {name!r}; one of {MASK_NAMES}")
        if self._backend == "adios2":
            from neurde.io.rollout.backends.adios2.geometry import (
                read_geometry_mask as read_bp_mask,
            )

            return read_bp_mask(self._path, name)
        from neurde.io.rollout.backends.hdf5.geometry import read_geometry_mask

        assert self._handle is not None
        return read_geometry_mask(self._handle, name)

    def read_geometry_history(self) -> GeometryHistory:
        """
        Load the geometry that the run starts with and the changes that it records.

        Offline viz requires it. A HDF5 history reads a change when it is asked for it,
        so the reader has to stay open while the history is in use.

        Returns:
            The history of the geometry of the rollout.
        """
        if self._backend == "adios2":
            from neurde.io.rollout.backends.adios2.geometry import (
                read_geometry_history as read_bp_history,
            )

            return read_bp_history(self._path)
        from neurde.io.rollout.backends.hdf5.geometry import read_geometry_history

        assert self._handle is not None
        return read_geometry_history(self._handle)

    def read_slab(
        self,
        field: str,
        time_index: int,
        *,
        sim: int = 0,
        channel: int = 0,
        source: str = "observables",
    ) -> np.ndarray:
        """
        Load one field at one saved time as a spatial array.

        The method raises ``IndexError`` if *time_index* is outside the saved steps. It
        raises ``KeyError`` if *field* is not in *source*.

        Args:
            field: The dataset name inside *source*, such as ``"density"`` or ``"F"``.
            time_index: The saved-step index, counted from 0. A negative value counts
                from the end, so ``-1`` is the last written step.
            sim: The trajectory index in a multi-sim file. It is almost always 0.
            channel: The component along the on-disk channel axis. Use 0 for scalars.
                For ``velocity`` and ``magnetic_field``, 0 is x and 1 is y.
            source: The group to read from: ``"observables"`` (default),
                ``"mesoscopic"`` or ``"dists"``.

        Returns:
            The slab, shape ``(*spatial,)`` and float64, with no batch, channel or time
            axis.
        """
        meta = self.meta()
        t_idx = resolve_time_index(meta.n_times, time_index)
        if self._backend == "hdf5":
            assert self._handle is not None
            return extract_slab_from_handle(
                self._handle,
                field,
                t_idx,
                sim=sim,
                channel=channel,
                source=source,
            )
        payload, _ = read_bp_step(str(self._path), t_idx)
        return extract_slab_from_bp_payload(
            payload,
            field,
            sim=sim,
            channel=channel,
            source=source,
        )

    def read_vector_slab(
        self,
        field: str,
        time_index: int,
        *,
        sim: int = 0,
    ) -> np.ndarray:
        """
        Load a vector observable as ``(C, *spatial)`` at a saved time.

        Prefer this method over :meth:`read_slab` for ``velocity`` and
        ``magnetic_field`` when the full channel axis is required, as for energy
        spectra.

        Args:
            field: The observable name.
            time_index: The saved-step index, counted from 0. A negative value counts
                from the end.
            sim: The trajectory index in a multi-sim file.

        Returns:
            The slab as a float64 array with its channel axis.
        """
        meta = self.meta()
        t_idx = resolve_time_index(meta.n_times, time_index)
        if self._backend == "hdf5":
            assert self._handle is not None
            return extract_vector_slab_from_handle(
                self._handle,
                field,
                t_idx,
                sim=sim,
            )
        payload, _ = read_bp_step(str(self._path), t_idx)
        return extract_vector_slab_from_bp_payload(payload, field, sim=sim)

    def read_slab_batch(
        self,
        field: str,
        time_indices: list[int] | range,
        *,
        sim: int = 0,
        channel: int = 0,
        source: str = "observables",
    ) -> list[np.ndarray]:
        """
        Load one field at several saved times.

        The method calls :meth:`read_slab` for each index.

        Args:
            field: The dataset name inside *source*.
            time_indices: The saved-step indices.
            sim: The trajectory index in a multi-sim file.
            channel: The component along the on-disk channel axis.
            source: The group to read from.

        Returns:
            The slabs, one for each index, in order.
        """
        return [
            self.read_slab(field, t_idx, sim=sim, channel=channel, source=source)
            for t_idx in time_indices
        ]

    def iter_slabs(
        self,
        field: str,
        time_indices: list[int] | range,
        *,
        sim: int = 0,
        channel: int = 0,
        source: str = "observables",
    ) -> Iterator[np.ndarray]:
        """
        Iterate over the slabs of one field at several saved times.

        The method yields the results of :meth:`read_slab` without holding every frame
        in memory.

        Args:
            field: The dataset name inside *source*.
            time_indices: The saved-step indices.
            sim: The trajectory index in a multi-sim file.
            channel: The component along the on-disk channel axis.
            source: The group to read from.

        Yields:
            The slab of each index, in order.
        """
        for t_idx in time_indices:
            yield self.read_slab(field, t_idx, sim=sim, channel=channel, source=source)

    def read_field_series(
        self,
        field: str,
        *,
        sim: int = 0,
        channel: int = 0,
        source: str = "observables",
    ) -> np.ndarray:
        """
        Load every saved time of one field as float64, shape ``(T, *spatial)``.

        Args:
            field: The dataset name inside *source*.
            sim: The trajectory index in a multi-sim file.
            channel: The component along the on-disk channel axis.
            source: The group to read from.

        Returns:
            The series along the time axis.

        Raises:
            ValueError: If an HDF5 dataset has an unsupported number of dimensions.
        """
        meta = self.meta()
        if self._backend == "hdf5":
            assert self._handle is not None
            handle = self._handle
            path = grouped_dataset_path(handle, source, field)
            data = np.asarray(handle[path][sim], dtype=np.float64)
            if data.ndim == 2:
                return data
            if data.ndim == 3:
                return data[channel]
            if data.ndim == 4:
                return data[channel]
            raise ValueError(f"Unsupported shape {data.shape} for {path}")
        return np.stack(
            [
                self.read_slab(field, t, sim=sim, channel=channel, source=source)
                for t in range(meta.n_times)
            ],
            axis=0,
        )

    def read_time_values(self, *, channel: str = "physical") -> np.ndarray:
        """
        Return the time axis of the rollout.

        The channel ``"physical"`` returns the elapsed time in the file's time unit. The
        channel ``"convection"`` returns the dimensionless convective time when the file
        records it. The method falls back to the step index only when no physical time
        exists.

        Args:
            channel: ``"physical"`` or ``"convection"``.

        Returns:
            The time values as a float64 array.

        Raises:
            KeyError: If *channel* is ``"convection"`` and an ADIOS2 step holds no
                convective time.
        """
        meta = self.meta()
        if self._backend == "hdf5":
            assert self._handle is not None
            return read_time_values_from_handle(
                self._handle, meta.n_times, channel=channel
            )
        time_key = time_disk_path(
            "time_convection" if channel == "convection" else "time"
        )
        times: list[float] = []
        for step in range(meta.n_times):
            payload, _ = read_bp_step(str(self._path), step)
            if time_key in payload:
                raw = np.asarray(payload[time_key]).reshape(-1)
                times.append(float(raw[0] if raw.size else step))
            elif channel == "convection":
                raise KeyError(time_key)
            else:
                times.append(float(step))
        return np.asarray(times, dtype=np.float64)

    def recorded_slots(self, *, sim: int = 0) -> np.ndarray:
        """
        List the time-axis slots that hold a recorded frame, ascending.

        A thinned or interrupted HDF5 rollout leaves the other slots at the fill value
        (NaN). A loop over ``range(meta.n_times)`` then reads blank frames, so loop over
        these slots. An ADIOS2 rollout writes a step for each recorded frame, so every
        slot counts.

        Args:
            sim: The trajectory index in a multi-sim file.

        Returns:
            The slot indices.
        """
        if self._backend == "hdf5":
            assert self._handle is not None
            return recorded_time_slots(self._handle, sim=sim)
        return np.arange(self.meta().n_times)
