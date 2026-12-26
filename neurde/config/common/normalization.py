# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the config of each normalization scheme, and NORMALIZATION_CONFIGS.

A normalization block is ``{type, <the scheme's fields>}``. Each config registers with
``NORMALIZATION_CONFIGS`` under its ``type``, and its scheme class registers under the
same name in ``neurde.normalization.scheme``. A plugin adds a scheme by registering both.

Two keys hold such a block. ``data_normalization`` of a run normalizes the variables of
the solver's inputs, and is undone. ``feature_normalization`` of a learned collision
normalizes what its network reads and denormalizes what it writes. A run always computes
in lattice units (``neurde.normalization.SOLVER_UNITS``), whatever the two say.

The file is in the config layer because the collision configs and ``run_models`` import it.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, SerializeAsAny

from neurde.config.variants import Variants


class NormalizationConfigBase(BaseModel):
    """The field that every normalization config has: the tag of its scheme."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: str
    """Which scheme reads the block."""


NORMALIZATION_CONFIGS = Variants("normalization", NormalizationConfigBase)
"""The models of a normalization block by ``type``: a scheme registers its own."""


NormalizationConfig = Annotated[
    SerializeAsAny[NormalizationConfigBase],
    BeforeValidator(NORMALIZATION_CONFIGS.validate),
]
"""A normalization block of any scheme, built in or from a plugin."""


@NORMALIZATION_CONFIGS.register
class NoNormalizationConfig(NormalizationConfigBase):
    """Leave the tensor as it is: the normalization is off."""

    type: Literal["none"] = "none"


@NORMALIZATION_CONFIGS.register
class BatchNormalizationConfig(NormalizationConfigBase):
    """
    Centre and scale to unit standard deviation, with the statistics of each batch.

    Eval mode uses running statistics that training learned.
    """

    type: Literal["batch"] = "batch"
    # One statistic for each channel, so a vector field gets one for each component. The
    # default is one scalar for the whole variable.
    per_channel: bool = False


@NORMALIZATION_CONFIGS.register
class MeanCenterStdConfig(NormalizationConfigBase):
    """
    Subtract the mean and divide by the standard deviation of each channel.

    The trainer computes both once on the train split and then freezes them.
    """

    type: Literal["mean_center_std"] = "mean_center_std"


@NORMALIZATION_CONFIGS.register
class RobustAsinhConfig(NormalizationConfigBase):
    """
    Centre on the median, divide by a robust scale and compress by ``asinh``.

    The scale is the median absolute deviation. The trainer fits both once on the train
    split and then freezes them. The result is linear where the tensor is typical and
    logarithmic in the tails.

    So a sparse, heavy-tailed feature reaches the network at order 1 whatever its units.
    An example is a nonequilibrium departure of ``1e-6`` beside a macroscopic field of
    order 1. A model that is not fitted passes its features through unchanged.
    """

    type: Literal["robust_asinh"] = "robust_asinh"
