# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The opener of grouped rollout files and the in-memory handle of a BP rollout.

The file infers the backend from a path suffix, defines ``ArrayDataset`` and
``InMemoryRolloutFile``, and opens a rollout file for reading.

The readers, ``neurde.io.dataset.resolve`` and ``adios2/grouped.py`` import it. The
in-memory classes give a BP rollout the ``h5py`` interface, so the readers use one code
path for both backends.
"""

from __future__ import annotations

from collections.abc import Callable, KeysView, Mapping, Sequence
from pathlib import Path
from types import EllipsisType
from typing import Literal, Self, overload

import h5py
import numpy as np
from numpy.typing import ArrayLike

from neurde.config.common.rollout_backends import (
    RolloutBackendOrAuto,
    require_readable_rollout_backend,
)
from neurde.io.rollout.contract import ADIOS2_ROLLOUT_SUFFIXES, HDF5_ROLLOUT_SUFFIXES


def infer_rollout_read_backend(path: Path) -> RolloutBackendOrAuto:
    """
    Infer the read backend from a file suffix.

    Args:
        path: The rollout path.

    Returns:
        ``"adios2"`` for a BP suffix and ``"hdf5"`` for an HDF5 suffix.

    Raises:
        ValueError: If the suffix names no backend.
    """
    suffix = path.suffix.lower()
    if suffix in ADIOS2_ROLLOUT_SUFFIXES:
        return "adios2"
    if suffix in HDF5_ROLLOUT_SUFFIXES:
        return "hdf5"
    raise ValueError(
        f"Cannot infer rollout read backend from suffix {suffix!r}; "
        "pass backend='hdf5' or 'adios2' explicitly."
    )


type AxisIndex = int | slice | EllipsisType | Sequence[int] | np.ndarray
type ArrayIndex = AxisIndex | tuple[AxisIndex, ...]


class ArrayDataset:
    """
    An in-memory dataset with the ``shape`` and slicing API of an HDF5 dataset.

    Indexing follows the rules of h5py. An integer drops its axis, and a list or an
    array selects along its own axis only. NumPy would broadcast an integer and a list
    that a slice separates against each other, and it would put their axis first. The
    cells of ``[sim, :, times]`` would then come out as ``(times, C, ...)``.

    Args:
        data: The array to hold.

    Attributes:
        attrs: The dataset attributes by name. The dataset starts with none.
    """

    def __init__(self, data: np.ndarray) -> None:
        self._data = np.asarray(data)
        self.attrs: dict[str, str] = {}

    @property
    def shape(self) -> tuple[int, ...]:
        """The shape of the array."""
        return self._data.shape

    @property
    def dtype(self) -> np.dtype:
        """The dtype of the array."""
        return self._data.dtype

    @property
    def ndim(self) -> int:
        """The number of dimensions of the array."""
        return self._data.ndim

    @property
    def size(self) -> int:
        """The number of elements of the array."""
        return self._data.size

    def __getitem__(self, item: ArrayIndex) -> np.ndarray:
        """Select from the data with the indexing rules of h5py."""
        index = item if isinstance(item, tuple) else (item,)
        at = next((i for i, entry in enumerate(index) if entry is Ellipsis), None)
        if at is not None:
            fill = (slice(None),) * (self._data.ndim - len(index) + 1)
            index = (*index[:at], *fill, *index[at + 1 :])
        data = self._data
        axis = 0
        for entry in index:
            if isinstance(entry, int | np.integer):
                data = np.take(data, entry, axis=axis)
            else:
                data = data[(slice(None),) * axis + (entry,)]
                axis += 1
        return data

    def __setitem__(self, item: ArrayIndex, value: ArrayLike) -> None:
        self._data[item] = value


class InMemoryRolloutFile:
    """
    A grouped rollout layout in memory, with the random access of an HDF5 file.

    Args:
        datasets: The arrays by dataset path.
        attrs: The file attributes by name.

    Attributes:
        attrs: The file attributes by name.
    """

    def __init__(
        self, datasets: Mapping[str, np.ndarray], attrs: Mapping[str, str]
    ) -> None:
        self._datasets = {k: ArrayDataset(v) for k, v in datasets.items()}
        self.attrs = dict(attrs)

    def keys(self) -> KeysView[str]:
        """
        List the dataset paths.

        Returns:
            The view of the dataset paths.
        """
        return self._datasets.keys()

    def __getitem__(self, key: str) -> ArrayDataset:
        return self._datasets[key]

    def __contains__(self, key: str) -> bool:
        return key in self._datasets

    def visititems(self, callback: Callable[[str, ArrayDataset], None]) -> None:
        """
        Call a function on every dataset.

        Args:
            callback: The function that takes the dataset path and the dataset.
        """
        for name, dataset in self._datasets.items():
            callback(name, dataset)

    def close(self) -> None:
        """
        Close the file.

        The method does nothing, because the file holds only memory.
        """
        return None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


@overload
def open_rollout_file(file_path: Path, *, backend: Literal["hdf5"]) -> h5py.File: ...


@overload
def open_rollout_file(
    file_path: Path, *, backend: Literal["adios2"]
) -> InMemoryRolloutFile: ...


@overload
def open_rollout_file(
    file_path: Path, *, backend: RolloutBackendOrAuto = "auto"
) -> h5py.File | InMemoryRolloutFile: ...


def open_rollout_file(
    file_path: Path,
    *,
    backend: RolloutBackendOrAuto = "auto",
) -> h5py.File | InMemoryRolloutFile:
    """
    Open a grouped rollout file for reading.

    With the backend ``"auto"``, the suffix selects the backend: ``.h5`` or ``.hdf5``
    for HDF5 and ``.bp`` for ADIOS2. An explicit backend checks the suffix. The HDF5
    branch registers the ``hdf5plugin`` filters. The ADIOS2 branch reads the whole
    stream into memory.

    Args:
        file_path: Path of the rollout file.
        backend: The IO backend, or ``"auto"`` to infer it from the suffix.

    Returns:
        An open ``h5py`` file for HDF5 and an in-memory handle for ADIOS2.

    Raises:
        ValueError: If the suffix does not fit the backend, or the backend is not one
            that Neurde reads (``hdf5`` or ``adios2``). The message names the backend.
    """
    resolved = require_readable_rollout_backend(
        infer_rollout_read_backend(file_path) if backend == "auto" else backend
    )
    suffix = file_path.suffix.lower()
    if resolved == "hdf5":
        if suffix not in HDF5_ROLLOUT_SUFFIXES:
            raise ValueError(
                f"backend='hdf5' requires suffix {sorted(HDF5_ROLLOUT_SUFFIXES)}; "
                f"got {suffix!r} on {file_path}"
            )
        from neurde.io.rollout.backends.hdf5.plugin_compat import (
            register_hdf5plugin_filters,
        )

        register_hdf5plugin_filters()
        return h5py.File(str(file_path), "r")
    if suffix not in ADIOS2_ROLLOUT_SUFFIXES:
        raise ValueError(
            f"backend='adios2' requires suffix {sorted(ADIOS2_ROLLOUT_SUFFIXES)}; "
            f"got {suffix!r} on {file_path}"
        )
    from neurde.io.rollout.backends.adios2.grouped import load_bp_rollout

    return load_bp_rollout(file_path)
