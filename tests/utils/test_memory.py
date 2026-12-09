# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The memory log line (`neurde.utils.memory`): host-only on CPU, with the GPU on
CUDA."""

from __future__ import annotations

import pytest
import torch
from neurde.utils.memory import memory_log_line
from tests.support.externals import cuda_memory


def test_a_cpu_line_has_the_host_only() -> None:
    line = memory_log_line("cpu", label="memory step=0")

    assert line.startswith("[memory step=0] system used ")
    assert line.endswith(" GiB")
    assert "GPU" not in line


def test_a_cuda_line_adds_the_driver_and_the_allocator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cuda_memory(
        monkeypatch,
        host_used=2.0,
        host_total=4.0,
        gpu_used=3.0,
        gpu_total=8.0,
        allocated=1.0,
        reserved=2.0,
    )

    line = memory_log_line(torch.device("cuda", 0), label="memory step=0")

    assert line == (
        "[memory step=0] system used 2.00/4.00 GiB; GPU used 3.00/8.00 GiB; "
        "torch alloc/reserved 1.00/2.00 GiB"
    )
