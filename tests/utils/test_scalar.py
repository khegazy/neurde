# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Scalar coercion (`neurde.utils.scalar`): Python numbers read from scalar tensors."""

from __future__ import annotations

import torch
from neurde.utils.scalar import as_float, as_int


def test_as_int_and_as_float_read_scalar_tensors() -> None:
    assert as_int(3) == 3
    assert as_int(torch.tensor(4, dtype=torch.int64)) == 4
    assert as_float(1.5) == 1.5
    assert as_float(torch.tensor(2.5)) == 2.5
