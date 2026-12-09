# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
How the test session configures the process it runs in.

Two facts about the machine would otherwise decide what a test computes and how long
it takes, so `tests/conftest.py` fixes them once, before any test runs:

- **Threads.** Under pytest-xdist every worker is a torch process, and torch sizes its
  intra-op pool to the machine. 32 workers on a 16-core CPU each spawn ~16 threads, and
  the contention made the suite 10x slower than one thread per worker. A parallel run
  pins one thread per worker (`parallel_thread_pins`); a serial run keeps torch's default,
  which is the fast one for a single large test.
- **Devices.** `get_device(None)` is ``cuda`` whenever one exists, so a test that does
  not state a device silently ran on the GPU on a machine that had one, and on the CPU
  everywhere else (CI, a laptop). The suite is a CPU suite: the GPU is hidden unless the
  run selects ``gpu`` tests (`selects_gpu`).
"""

from __future__ import annotations

import re

THREAD_PIN_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
"""Read by torch's OpenMP / MKL pools when a process starts; workers and the app
subprocesses a test spawns inherit them."""

_POSITIVE_GPU = re.compile(r"(?<!not )\bgpu\b")


def selects_gpu(markexpr: str) -> bool:
    """
    Whether a ``-m`` expression asks for ``gpu`` tests, not merely mentions them.

    The default (``not slow and not gpu``) does not; ``-m gpu`` and ``-m "gpu or slow"``
    do.
    """
    return _POSITIVE_GPU.search(markexpr) is not None


def parallel_thread_pins(environ: dict[str, str]) -> dict[str, str]:
    """
    One thread per worker, unless the caller has sized a pool already.

    All or nothing: torch lets ``MKL_NUM_THREADS`` win over ``OMP_NUM_THREADS``, so
    pinning one beside a caller's other would override what they asked for.
    """
    if any(name in environ for name in THREAD_PIN_VARIABLES):
        return {}
    return {name: "1" for name in THREAD_PIN_VARIABLES}
