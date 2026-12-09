# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The NVTX range context manager that labels a stage on the Nsight Systems host timeline.

The simulation loop and every solver family call :func:`nvtx_range`. It sits in one file
that imports only the environment switch.

``NEURDE_NVTX=1`` turns the ranges on. Without it :func:`nvtx_range` returns a shared
no-op context, so a normal run pays one environment read per range and nothing reaches
the profiler. ``nsys`` shows a range as a labelled bar on the thread that ran it and
projects it onto the GPU rows. So the kernels launched inside a range are read off the
stage that launched them.

A range is emitted only from eager code. ``torch.compile`` cannot trace an NVTX call,
because it returns a non-tensor, and a graph break would also split the fused kernels
being profiled. A context manager of its own that a graph break lands inside makes
Dynamo give up on the frame. So inside a function that is being traced
:func:`nvtx_range` is the same shared no-op context as with the profiler off. In a
compiled run the stages are the eager code around the compiled regions. A compiled
region is one bar over its fused Triton kernels. An eager run (``launch.compile=false``)
shows every stage.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from types import TracebackType

import torch

from neurde.utils.env import env_flag

NVTX_ENV = "NEURDE_NVTX"

_NO_RANGE: AbstractContextManager[None] = nullcontext()


class _Range:
    """One NVTX range, pushed on entry and popped on exit."""

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name

    def __enter__(self) -> None:
        torch.cuda.nvtx.range_push(self.name)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        torch.cuda.nvtx.range_pop()


def nvtx_range(name: str) -> AbstractContextManager[None]:
    """
    Return a context that labels the enclosed stage in an Nsight Systems trace.

    A ``NEURDE_NVTX`` value that is not a switch raises the ``ValueError`` of
    :func:`~neurde.utils.env.env_flag`.

    Args:
        name: The label of the stage.

    Returns:
        A shared no-op context while ``torch.compile`` traces or when ``NEURDE_NVTX`` is
        off. Otherwise a context that pushes the range on entry and pops it on exit.
    """
    if torch.compiler.is_compiling() or not env_flag(NVTX_ENV):
        return _NO_RANGE
    return _Range(name)
