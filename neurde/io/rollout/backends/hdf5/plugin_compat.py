# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The optional HDF5 filter registration through ``hdf5plugin`` (Blosc2, LZ4 and others).

The file registers the ``hdf5plugin`` filters with libhdf5, keeps their log messages out
of the app logs, and sets the Blosc2 thread count.

``compression.py``, ``writer.py``, ``external.py``, ``read/file.py`` and the
coarse-graining HDF5 store import it. The ``hdf5plugin`` package is optional, so the
guard for its import sits in this one file.
"""

from __future__ import annotations

import logging
import os
from types import ModuleType

_HDF5PLUGIN_LOG_FILTER_ATTACHED = False


class _Hdf5PluginRegisterLogFilter(logging.Filter):
    """Drop the ``hdf5plugin`` ``register(force=False)`` messages on repeat calls."""

    _neurde_marker = True

    def filter(self, record: logging.LogRecord) -> bool:
        return " filter already loaded, skip it." not in record.getMessage()


def _attach_hdf5plugin_log_filter() -> None:
    """Attach the log filter before ``hdf5plugin`` first registers its filters."""
    global _HDF5PLUGIN_LOG_FILTER_ATTACHED
    if _HDF5PLUGIN_LOG_FILTER_ATTACHED:
        return
    filt = _Hdf5PluginRegisterLogFilter()
    for name in ("hdf5plugin._utils", "hdf5plugin"):
        logger = logging.getLogger(name)
        if not any(getattr(f, "_neurde_marker", False) for f in logger.filters):
            logger.addFilter(filt)
    _HDF5PLUGIN_LOG_FILTER_ATTACHED = True


def _import_hdf5plugin() -> ModuleType:
    """
    Import ``hdf5plugin`` once per process.

    ``hdf5plugin._utils`` registers the embedded filters at import time. Do not call
    ``hdf5plugin.register(force=False)`` on every dataset create. That call logs
    ``"<name> filter already loaded, skip it."`` for each filter again.

    Returns:
        The ``hdf5plugin`` module.
    """
    _attach_hdf5plugin_log_filter()
    import hdf5plugin

    return hdf5plugin


def _silence_hdf5plugin_info_logs() -> None:
    """Keep the filter registration messages of ``hdf5plugin`` out of the app logs."""
    logging.getLogger("hdf5plugin").setLevel(logging.WARNING)
    logging.getLogger("hdf5plugin._utils").setLevel(logging.WARNING)


def usable_cpu_count() -> int:
    """
    Count the CPUs that this process may run on.

    The function prefers ``os.sched_getaffinity``, which respects cgroup and taskset
    limits on Linux. On other platforms it falls back to ``os.cpu_count()``.

    Returns:
        The CPU count, at least 1.
    """
    if hasattr(os, "sched_getaffinity"):
        try:
            return max(1, len(os.sched_getaffinity(0)))
        except (NotImplementedError, OSError):
            pass
    n = os.cpu_count()
    return max(1, n if n is not None else 1)


BLOSC2_MAX_AUTO_THREADS = 8
"""
The most threads Blosc2 uses when none are asked for.

A frame-sized chunk (10 MB, zstd level 1) compresses in 26 ms on one thread, 13 ms on
eight and 17 ms on thirty-two.
"""


def configure_blosc2_threads(nthreads: int | None) -> None:
    """
    Set the global Blosc and Blosc2 thread count for HDF5 filter compression.

    The high-level ``hdf5plugin.Blosc2`` helper does not pass thread counts into the
    filter. The C codec reads ``BLOSC2_NTHREADS`` or ``BLOSC_NTHREADS`` at runtime, so
    the function sets both. If the optional ``blosc2`` package is installed, the
    function also calls ``blosc2.set_nthreads``. A failure of that call is ignored. Call
    the function before opening HDF5 files or registering filters when possible.

    Args:
        nthreads: The thread count. ``None`` selects :func:`usable_cpu_count`, at most
            ``BLOSC2_MAX_AUTO_THREADS``. An integer of 1 or more sets that count. An
            integer below 1 changes nothing.
    """
    if nthreads is None:
        n = min(usable_cpu_count(), BLOSC2_MAX_AUTO_THREADS)
    else:
        n = nthreads
        if n < 1:
            return
    os.environ["BLOSC2_NTHREADS"] = str(n)
    os.environ["BLOSC_NTHREADS"] = str(n)
    try:
        import blosc2

        set_fn = getattr(blosc2, "set_nthreads", None)
        if callable(set_fn):
            set_fn(n)
    except Exception:  # blosc2 is an optional extra; its thread count is a tuning knob
        pass


def register_hdf5plugin_filters() -> bool:
    """
    Register the bundled filters with libhdf5, so that compressed datasets can be read.

    Call it from any code path that opens HDF5 files that might use those filters.

    Returns:
        ``False`` if ``hdf5plugin`` is not installed, and ``True`` otherwise.
    """
    _silence_hdf5plugin_info_logs()
    try:
        _import_hdf5plugin()
    except ImportError:
        return False
    return True


def require_hdf5plugin() -> None:
    """
    Check that ``hdf5plugin`` is available.

    The filters register on its first import.

    Raises:
        ImportError: If ``hdf5plugin`` is not installed.
    """
    _silence_hdf5plugin_info_logs()
    try:
        _import_hdf5plugin()
    except ImportError as e:
        raise ImportError(
            "HDF5 Blosc2 compression requires the 'hdf5plugin' package "
            "(``pip install hdf5plugin``)."
        ) from e
