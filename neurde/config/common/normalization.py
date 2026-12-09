# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the feature norm and the front end of a learned model's inputs.

``NormalizationType`` is the batch-norm switch for model inputs. ``FrontEndConfig`` is
the median, MAD and asinh transform that the trainer fits on the train split. A run
always computes in lattice units (``neurde.normalization.SOLVER_UNITS``), whether or not
its networks batch-normalize their inputs. The two are independent.

The file is separate because ``neurde.normalization``, ``components.stabilizer`` and
``run_models`` import it. Each reads one or both classes.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

NormalizationType = Literal["none", "batch"]
"""
The machine-learning normalization that a model applies to its inputs.

``batch`` centres each variable and scales it to unit standard deviation, with running
statistics. ``none`` leaves the inputs as they are. The choice is a property of the
model, not of the data. Two models in one step can want different ones, and each undoes
only its own.
"""


class FrontEndConfig(BaseModel):
    """
    What a learned model does to its features before the network sees them.

    Each channel is centred on its median and divided by a robust scale, the median
    absolute deviation. The trainer fits both once on the train split and then freezes
    them. The result is compressed by ``asinh``. That is linear where the feature is
    typical and logarithmic in the tails.

    So a sparse, heavy-tailed feature reaches the network at order 1 whatever its units.
    An example is a nonequilibrium departure of ``1e-6`` beside a macroscopic field of
    order 1. The fit is a pre-pass of the trainer. A model that is not fitted passes its
    features through unchanged.
    """

    model_config = ConfigDict(extra="forbid")

    # ``none`` leaves the features as they are, fitted or not.
    transform: Literal["asinh", "none"] = "asinh"
    # The number of train batches that the pre-pass reads.
    fit_batches: int = Field(default=16, ge=1)
    # The number of cells sampled from each batch, for each channel.
    cells_per_batch: int = Field(default=1 << 16, ge=1)
