# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Fixtures shared by the Hermite and Grad tests."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch


@pytest.fixture(autouse=True)
def _pin_float32_matmul_highest_for_parity() -> Iterator[None]:
    """
    Compile / float32 parity needs IEEE fp32 matmul.

    Earlier suite tests may call ``neurde.get_model`` / compile helpers, which set
    ``torch.set_float32_matmul_precision("high")`` (TF32). That pollutes later
    eager-vs-compile checks beyond the float32 tolerances of these tests, so every
    test here runs at ``"highest"`` and restores the previous setting.
    """
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)
