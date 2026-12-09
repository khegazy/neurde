# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define PrecisionConfig, the ``precision:`` block of dtype and mixed-precision settings.

The block sets the dtype of the physics, the data and the weights, and the switch and
dtype of mixed precision for learned networks. This file is separate because
:mod:`neurde.training.amp` and :mod:`neurde.context.precision` read it, and it is public
API (:mod:`neurde.public`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    import torch


class PrecisionConfig(BaseModel):
    """
    The floating-point precision of a run.

    ``dtype`` is the precision of the physics, the data and the model weights. It is the
    one home of a run's precision, so nothing else states a dtype beside it.

    Mixed precision (``amp_enabled``) changes only the forwards of learned networks.
    They run in ``amp_dtype`` under autocast, on CUDA only. The physics, the
    renormalization and the collide-stream path stay in ``dtype``
    (:class:`~neurde.context.precision.PrecisionPolicy`).

    Examples:
        >>> from neurde.api.config import PrecisionConfig
        >>> PrecisionConfig().torch_dtype
        torch.float64
        >>> PrecisionConfig(dtype="float32").torch_dtype
        torch.float32

        A key that the model does not have is refused, so a misspelt one cannot pass:

        >>> from pydantic import ValidationError
        >>> try:
        ...     PrecisionConfig(dtype="float32", mixed=True)
        ... except ValidationError as error:
        ...     print(error.errors()[0]["msg"])
        Extra inputs are not permitted
    """

    model_config = ConfigDict(extra="forbid")

    dtype: str = "torch.float64"
    """A torch dtype name, such as ``torch.float64`` or ``float32``."""
    amp_enabled: bool = False
    """
    Autocast the learned stabilizer, closure and solver forwards in ``amp_dtype``.

    The matching ``eval_*`` tasks autocast too. When false, the whole run is in
    ``dtype``.
    """
    amp_dtype: Literal["bf16", "fp16"] = "bf16"
    """The autocast dtype when ``amp_enabled``."""

    @property
    def torch_dtype(self) -> torch.dtype:
        """The ``dtype`` as a torch dtype."""
        from neurde.utils.device import get_dtype

        return get_dtype(self.dtype)
