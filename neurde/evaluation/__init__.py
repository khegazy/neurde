# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The evaluation of a model: the metric terms that a loss and an eval share.

The package re-exports ``Metrics``. The evaluation pass, the eval run, the checkpoint
loader and the error norms are in their own modules and are imported by path.
"""

from neurde.evaluation.metrics import Metrics

__all__ = ["Metrics"]
