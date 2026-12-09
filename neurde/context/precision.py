# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The dtypes a learned component runs in: the physics', the network's and the autocast's.

`PrecisionPolicy` holds the three dtypes. `neurde.training.amp` builds it from the
precision config. The learned collisions, the stabilizer nets and the learned equilibrium
closures read it. It is separate from `Numeric` (`neurde.context.numeric`) because
`Numeric` fixes the dtype and device of the physics, and the policy adds the dtypes of
the network.

One object decides all three, so that a model never rebuilds the choice from a flag and
a dtype kept side by side. The rule it carries:

* the **physics** (the carrier, every difference, chart and scale) stays in
  :attr:`PrecisionPolicy.physics`, which is ``precision.dtype``.
* the **network** body is computed in :attr:`PrecisionPolicy.network`. That is the
  physics' dtype, or float32 when mixed precision is on. Autocast does not downcast
  float64, so the weights must be float32 first.
* inside :meth:`PrecisionPolicy.autocast_context` the network's matmuls and convolutions
  run in :attr:`PrecisionPolicy.autocast` (bfloat16 or float16), on CUDA only.

The cast of the features to the network's dtype is the last step before the network. The
cast of the output back to the physics' dtype is the first step after it.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PrecisionPolicy:
    """
    The dtypes of one run's learned components (see the module docstring).

    Args:
        physics: The dtype of the physics: the carrier, every difference, chart and
        scale.
        autocast: The reduced dtype of the network's autocast region, bfloat16 or
            float16. None means no mixed precision.

    Raises:
        ValueError: If *autocast* is neither None, bfloat16 nor float16.
    """

    physics: torch.dtype
    autocast: torch.dtype | None = None

    def __post_init__(self) -> None:
        if self.autocast not in (None, torch.bfloat16, torch.float16):
            raise ValueError(
                f"autocast must be bfloat16 or float16, got {self.autocast}"
            )

    @property
    def mixed(self) -> bool:
        """Whether mixed precision is on, which is whether `autocast` is set."""
        return self.autocast is not None

    @property
    def network(self) -> torch.dtype:
        """The dtype of the network's weights and of the features it is handed."""
        return torch.float32 if self.mixed else self.physics

    @property
    def needs_grad_scaler(self) -> bool:
        """
        Whether the autocast dtype needs a gradient scaler.

        Float16 underflows a gradient that bfloat16's range holds.
        """
        return self.autocast == torch.float16

    def autocast_context(self, device: torch.device) -> torch.autocast:
        """
        Return the region the network body runs in.

        The region is reduced on CUDA and does nothing elsewhere.

        Args:
            device: The device of the network. The region reduces only if this is a CUDA
                device and CUDA is available.

        Returns:
            The autocast context. It is enabled only when `mixed` is true and the device
            is CUDA.
        """
        on_cuda = device.type == "cuda" and torch.cuda.is_available()
        return torch.autocast(
            device_type="cuda" if on_cuda else "cpu",
            dtype=self.autocast or torch.bfloat16,
            enabled=self.mixed and on_cuda,
        )
