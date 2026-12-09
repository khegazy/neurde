# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The metric field type aliases and the run facts that every term kernel reads.

``TermKernels`` holds the spatial dimensions, the device and the spatial indices of the
run. ``Metrics`` sets them, and the four term families inherit them, so no family
imports another family. A term of a loss or an evaluation names one kernel, a method of
one family. ``Metrics`` binds the kernel to its parameters and calls it with the
prediction and the target of each variable it scores.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

# Flat input/target/pred buckets from :meth:`SupervisedSample.flat_*` (tensor merge).
type MetricFieldDict = Mapping[str, torch.Tensor]
# Per-term slice (field tensor) or full dict (``observables: all``).
type MetricTensorOrDict = torch.Tensor | MetricFieldDict
# What a term is handed as ``pred``: that, or (``jac_reg``) the dict with the scratch
# bags a forward left beside it (:attr:`PhysicsBuckets.scratch`).
type MetricPred = MetricTensorOrDict | Mapping[str, torch.Tensor | dict[str, Any]]


class TermKernels:
    """
    The run facts that the kernels of every family read.

    ``Metrics`` sets them.

    Attributes:
        N_spatial_dims: The number of spatial axes of a field. They are its last axes.
        is_temporal: True if the fields have a time axis.
        device: The device of the tensors the kernels make.
        spatial_indices: The indices of the spatial axes, counted from the end: ``-1``
            first.
    """

    N_spatial_dims: int
    is_temporal: bool
    device: torch.device
    spatial_indices: tuple[int, ...]
    _huber_loss_fn: torch.nn.HuberLoss
