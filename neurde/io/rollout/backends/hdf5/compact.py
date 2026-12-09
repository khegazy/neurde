# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The copy-and-replace step that reclaims the chunk storage of a rollout HDF5 file.

The file provides ``compact_hdf5_file``. It copies a rollout HDF5 file into a fresh file
and replaces the original, so the size on disk matches the trimmed shapes.

``hdf5/writer.py`` calls it and ``test_compact`` tests it. It is a separate file because
it copies whole files with ``h5py``, where ``trim.py`` and ``grow.py`` resize the
datasets of one open file.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import h5py

from neurde.io.rollout.contract import ROLLOUT_HDF5_LIBVER


def compact_hdf5_file(
    path: os.PathLike[str] | str,
    *,
    log: Callable[[str], Any] | None = None,
) -> Path:
    """
    Copy a file to a fresh HDF5 file and replace the original with the copy.

    A ``resize`` to a smaller shape does not reclaim chunk storage. Compacting after a
    trim gives a file size that matches the retained time slots. If the copy fails, the
    function removes the partial copy and raises the error again.

    Args:
        path: Path of the rollout HDF5 file.
        log: A callable that takes one message string, or ``None`` for no logging. The
            function reports the file size before and after.

    Returns:
        The path of the compacted file, equal to *path*.

    Raises:
        FileNotFoundError: If *path* is not a file.
    """
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(src)
    parent = src.parent
    with tempfile.NamedTemporaryFile(
        dir=parent,
        prefix=f".{src.stem}.compact.",
        suffix=src.suffix,
        delete=False,
    ) as tmp_file:
        tmp_path = Path(tmp_file.name)
    try:
        with (
            h5py.File(src, "r") as f_in,
            h5py.File(tmp_path, "w", libver=ROLLOUT_HDF5_LIBVER) as f_out,
        ):
            for key in f_in.keys():
                f_in.copy(key, f_out)
            for name, value in f_in.attrs.items():
                f_out.attrs[name] = value
        before = src.stat().st_size
        os.replace(tmp_path, src)
        after = src.stat().st_size
        if log is not None:
            log(
                f"compacted HDF5 rollout {src.name}: "
                f"{before / (1024**3):.2f} GiB -> {after / (1024**3):.2f} GiB"
            )
        return src
    except Exception:  # drop the partial copy, then re-raise
        tmp_path.unlink(missing_ok=True)
        raise
