# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.solver.compile.ensure_torch_runtime`: the process's matmul precision."""

from __future__ import annotations

from collections.abc import Generator

import pytest
import torch
from neurde.solver.compile import ensure_torch_runtime


@pytest.fixture(autouse=True)
def keep_matmul_precision() -> Generator[None]:
    before = torch.get_float32_matmul_precision()
    yield
    torch.set_float32_matmul_precision(before)


def test_a_single_precision_run_keeps_its_matmuls_out_of_tf32() -> None:
    """The moments of the populations are matmuls: in TF32 their products are rounded to
    10 bits, a relative 5e-4 in every momentum."""
    ensure_torch_runtime(torch.float32)

    assert torch.get_float32_matmul_precision() == "highest"


def test_a_double_precision_run_leaves_its_networks_the_tensor_cores() -> None:
    ensure_torch_runtime(torch.float64)

    assert torch.get_float32_matmul_precision() == "high"
