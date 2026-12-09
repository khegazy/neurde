# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The kernels of the Grad and Hermite machinery.

``reconstruct_engine`` holds the eager moment and reconstruction kernels. ``hermite_sum`` holds the Hermite sum, with its Triton kernel in ``hermite_sum_triton``.
"""

from __future__ import annotations

__all__: list[str] = []
