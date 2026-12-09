# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The forward, loss and backward strategies of a micro-batch segment.

A segment is a consecutive block of targets, a spaced block (IPTA, ``chunked``) or the
block of a surrogate. The package exports the three strategies and the helpers they
share from ``micro_batch.py``.
"""

from neurde.training.grad_strategies.block import run_block_surrogate_step
from neurde.training.grad_strategies.chunked import run_chunked_nonconsecutive_block
from neurde.training.grad_strategies.consecutive import run_consecutive_ar_block
from neurde.training.grad_strategies.micro_batch import (
    MicroBatchTensors,
    merge_batch_time,
    slice_micro_batch,
)

__all__ = [
    "MicroBatchTensors",
    "merge_batch_time",
    "run_block_surrogate_step",
    "run_chunked_nonconsecutive_block",
    "run_consecutive_ar_block",
    "slice_micro_batch",
]
