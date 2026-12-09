# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The hdf5plugin loader (`neurde.io.rollout.backends.hdf5.plugin_compat`): Blosc2 thread
setup and a quiet, idempotent plugin registration."""

from __future__ import annotations

import logging
import os
import subprocess
import sys

import pytest
from neurde.io.rollout.backends.hdf5.plugin_compat import (
    BLOSC2_MAX_AUTO_THREADS,
    configure_blosc2_threads,
    require_hdf5plugin,
    usable_cpu_count,
)


def test_configure_blosc2_threads_sets_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BLOSC2_NTHREADS", raising=False)
    monkeypatch.delenv("BLOSC_NTHREADS", raising=False)
    configure_blosc2_threads(8)
    assert os.environ.get("BLOSC2_NTHREADS") == "8"
    assert os.environ.get("BLOSC_NTHREADS") == "8"


def test_configure_blosc2_threads_none_uses_cpu_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("BLOSC2_NTHREADS", raising=False)
    monkeypatch.delenv("BLOSC_NTHREADS", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    if hasattr(os, "sched_getaffinity"):
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(4)))
    configure_blosc2_threads(None)
    assert os.environ.get("BLOSC2_NTHREADS") == "4"
    assert os.environ.get("BLOSC_NTHREADS") == "4"


def test_configure_blosc2_threads_none_stops_at_the_most_that_still_help(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("BLOSC2_NTHREADS", raising=False)
    monkeypatch.delenv("BLOSC_NTHREADS", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    if hasattr(os, "sched_getaffinity"):
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(64)))
    configure_blosc2_threads(None)
    assert os.environ.get("BLOSC2_NTHREADS") == str(BLOSC2_MAX_AUTO_THREADS)
    configure_blosc2_threads(16)
    assert os.environ.get("BLOSC2_NTHREADS") == "16"


def test_usable_cpu_count_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise(_pid: int) -> set[int]:
        raise OSError("no affinity")

    monkeypatch.setattr(os, "cpu_count", lambda: 6)
    if hasattr(os, "sched_getaffinity"):
        monkeypatch.setattr(os, "sched_getaffinity", _raise)
    assert usable_cpu_count() == 6


def test_configure_blosc2_threads_zero_is_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BLOSC2_NTHREADS", raising=False)
    configure_blosc2_threads(0)
    assert os.environ.get("BLOSC2_NTHREADS") is None


def test_require_hdf5plugin_idempotent_without_register_spam(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Repeated Blosc2 dataset setup must not re-log every embedded filter."""
    caplog.set_level(logging.INFO)
    require_hdf5plugin()
    first = sum(
        1 for r in caplog.records if " filter already loaded, skip it." in r.message
    )
    for _ in range(30):
        require_hdf5plugin()
    total = sum(
        1 for r in caplog.records if " filter already loaded, skip it." in r.message
    )
    assert total == first


def test_fresh_import_suppresses_hdf5plugin_register_spam() -> None:
    code = """
import logging
logging.basicConfig(level=logging.INFO, format="%(message)s")
from neurde.io.rollout.backends.hdf5.plugin_compat import require_hdf5plugin
for _ in range(25):
    require_hdf5plugin()
"""
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert out.count(" filter already loaded, skip it.") == 0
