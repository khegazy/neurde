# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define EntropicNativeDEQCollision, the config of the method ``native_deq``.

It registers with ``COLLISION_CONFIGS`` as ``("entropic", "native_deq")``. Each ``(type, method)`` has its
own module, so that the config tree mirrors the solver's ``collisions/`` tree.
"""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from neurde.config.collisions.common.base_collision import COLLISION_CONFIGS
from neurde.config.collisions.entropic.entropic import (
    EntropicBGKCollision,
    LearnedStabilizerConfig,
)


class DEQSolverConfig(BaseModel):
    """The fixed-point solve of a native DEQ stabilizer, with its gradient."""

    model_config = ConfigDict(extra="forbid")

    # The most iterations of the forward solve. The adjoint solve has
    # ``adjoint_max_iterations``.
    max_iterations: int = Field(default=18, ge=1)
    tol: float = Field(default=1e-2, ge=0.0)
    """
    The tolerance on the relative per-cell RMS residual of each sample.

    The residual is ``rms(g(y) − y) / rms(y)``. A value of 0 runs ``max_iterations``
    iterations.
    """
    damping: float = Field(default=0.1, gt=0.0, le=1.0)
    """
    The damping ``λ`` of the iterated map ``(1 − λ) y + λ g(y)``.

    The map has the same fixed point. The damping conditions it for longer-horizon
    training.
    """
    check_every: int = Field(default=1, ge=1)
    """
    The number of iterations between the host's looks at which samples have converged.

    Each look waits for the device and drops the converged samples from the work. One
    iteration was faster than four. The saved evaluations cost more than the waits.
    """
    adjoint: Literal["broyden", "neumann", "jacobian_free"] = "broyden"
    """
    How the backward pass applies ``(I − Jᵀ)⁻¹``.

    ``broyden`` solves it with Broyden's method. ``neumann`` uses a truncated Neumann
    series. ``jacobian_free`` drops it, which means ``I`` and jacobian-free
    backpropagation.
    """
    # The most iterations of the Broyden solve of the adjoint. Only ``adjoint: broyden``
    # reads it.
    adjoint_max_iterations: int = Field(default=18, ge=1)
    # The relative per-cell RMS residual below which the adjoint solve stops, as for
    # ``tol``. A value of 0 runs ``adjoint_max_iterations`` iterations. Only ``adjoint:
    # broyden`` reads it.
    adjoint_tol: float = Field(default=1e-2, ge=0.0)
    # The number of terms of the truncated Neumann series, the first being ``I``. Only
    # ``adjoint: neumann`` reads it.
    neumann_terms: int = Field(default=4, ge=1)


@COLLISION_CONFIGS.register
class EntropicNativeDEQCollision(LearnedStabilizerConfig, EntropicBGKCollision):
    """The entropy-root DEQ on the native solver (``DEQSolverConfig``)."""

    # The solve and its gradient (``solver``) and the entropy's implementation do not
    # change the function of the parameters.
    INTERFACE_EXEMPT: ClassVar[frozenset[str]] = (
        LearnedStabilizerConfig.INTERFACE_EXEMPT | {"solver"}
    )

    reads_equilibrium = True

    # The method that selects this class in ``COLLISION_CONFIGS``, with its type.
    method: Literal["native_deq"] = "native_deq"
    # The fixed-point solve and its implicit gradient.
    solver: DEQSolverConfig = Field(default_factory=DEQSolverConfig)
    # The channels of the encoder output and of the hidden layers of the update network.
    hidden_dim: int = 64
    # The number of layers of the update network, readout included. A value below 3
    # gives 3.
    num_layers: int = 5
    # The kernel size of the two encoder convolutions. It is odd and positive.
    encoder_kernel: int = 3
    # The kernel size of the update network, except its 1x1 readout. It is odd and
    # positive.
    update_kernel: int = 3
    # The activation after each convolution of the encoder and of the update network.
    activation: Literal["relu", "gelu", "silu", "tanh"] = "relu"
    # The gain in the residual hint ``sign(G) log(1 + gain |G|)``, with ``G`` the
    # entropy residual.
    residual_hint_gain: float = 1e10
    # The gain on the Newton step, clamped to ``[-1, 1]``, before its ``tanh``. Only the
    # ``newton`` hint reads it.
    newton_hint_gain: float = 1e3
    # The gain in the signed logarithm of ``dH/dalpha``. Only the ``derivative`` hint
    # reads it.
    derivative_hint_gain: float = 1e5
    # The direction hint. ``newton`` gives the Newton step through ``tanh``.
    # ``derivative`` gives ``dH/dalpha`` through a signed logarithm.
    physics_hint: Literal["newton", "derivative"] = "newton"
