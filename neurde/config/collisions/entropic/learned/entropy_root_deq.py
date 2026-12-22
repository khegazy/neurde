# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define EntropicEntropyRootDEQCollision, the config of the method ``entropy_root_deq``.

It registers with ``COLLISION_CONFIGS`` as ``("entropic", "entropy_root_deq")``. Each ``(type, method)`` has its
own module, so that the config tree mirrors the solver's ``collisions/`` tree.
"""

from __future__ import annotations

from typing import ClassVar, Literal

from neurde.config.collisions.common.base_collision import COLLISION_CONFIGS
from neurde.config.collisions.entropic.entropic import (
    EntropicBGKCollision,
    LearnedStabilizerConfig,
)


@COLLISION_CONFIGS.register
class EntropicEntropyRootDEQCollision(LearnedStabilizerConfig, EntropicBGKCollision):
    """
    The learned surrogate for the ELBM entropy root ``alpha⋆``.

    The model finds the fixed point with torchdeq.
    """

    # The fixed-point solve and its gradient: the same fixed point at any of these.
    INTERFACE_EXEMPT: ClassVar[frozenset[str]] = (
        LearnedStabilizerConfig.INTERFACE_EXEMPT
        | {
            "deq_max_iterations",
            "deq_tol",
            "f_solver",
            "b_solver",
            "deq_damping",
            "ift",
            "use_fixed_iter",
        }
    )

    reads_equilibrium = True

    # The method that selects this class in ``COLLISION_CONFIGS``, with its type.
    method: Literal["entropy_root_deq"] = "entropy_root_deq"
    # The most iterations of each solve, forward and backward. ``None`` means 18. The
    # ``deq`` type defaults to 30. The defaults differ and the presets set the value.
    deq_max_iterations: int | None = None
    # The stopping tolerance of the torchdeq solves, on the absolute residual norm of
    # each sample. ``None`` means 1e-3.
    deq_tol: float | None = None
    # The torchdeq forward solver: ``anderson``, ``broyden``, ``fixed_point_iter`` or
    # ``simple_fixed_point_iter``. ``None`` means ``broyden``.
    f_solver: str | None = None
    # The torchdeq backward solver, from the same names. ``None`` means ``broyden``.
    b_solver: str | None = None
    # Whether torchdeq differentiates the solution with the implicit function theorem.
    # ``None`` means true.
    ift: bool | None = None
    # Whether both solvers are ``fixed_point_iter``, which ignores ``f_solver`` and
    # ``b_solver``. ``None`` means false.
    use_fixed_iter: bool | None = None
    # The channels of the encoder output and of the hidden layers of the update network.
    # ``None`` means 64.
    hidden_dim: int | None = None
    # The number of layers of the update network, readout included. A value below 3
    # gives 3. ``None`` means 5.
    num_layers: int | None = None
    # The kernel size of the two encoder convolutions. It is odd and positive. ``None``
    # means 3.
    encoder_kernel: int | None = None
    # The kernel size of the update network, except its 1x1 readout. It is odd and
    # positive. ``None`` means 3.
    update_kernel: int | None = None
    # The activation after each convolution of the encoder and of the update network.
    activation: Literal["relu", "gelu", "silu", "tanh"] = "relu"
    # The gain in the residual hint ``sign(G) log(1 + gain |G|)``, with ``G`` the
    # entropy residual. ``None`` means 1e10.
    residual_hint_gain: float | None = None
    # The gain on the Newton step, clamped to ``[-1, 1]``, before its ``tanh``. Only the
    # ``newton`` hint reads it. ``None`` means 1e3.
    newton_hint_gain: float | None = None
    # The gain in the signed logarithm of ``dH/dalpha``. Only the ``derivative`` hint
    # reads it. ``None`` means 1e5.
    derivative_hint_gain: float | None = None
    # The direction hint. ``newton`` gives the Newton step through ``tanh``.
    # ``derivative`` gives ``dH/dalpha`` through a signed logarithm. ``None`` means
    # ``newton``.
    physics_hint: Literal["newton", "derivative"] | None = None
    # The damping of the latent update, in ``(0, 1]``. It does not change the fixed
    # point. ``None`` means 0.1.
    deq_damping: float | None = None
