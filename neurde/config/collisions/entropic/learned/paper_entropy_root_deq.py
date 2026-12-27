# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define EntropicPaperEntropyRootDEQCollision, the config of ``paper_entropy_root_deq``.

It registers with ``COLLISION_CONFIGS`` as ``("entropic", "paper_entropy_root_deq")``. Each ``(type, method)`` has its
own module, so that the config tree mirrors the solver's ``collisions/`` tree.
"""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import Field

from neurde.config.collisions.common.base_collision import COLLISION_CONFIGS
from neurde.config.collisions.entropic.entropic import LearnedEntropicBGKCollision


@COLLISION_CONFIGS.register
class EntropicPaperEntropyRootDEQCollision(LearnedEntropicBGKCollision):
    """
    The entropy-root DEQ as the entropic learned closure paper describes it.

    The code is in
    :mod:`neurde.solver.lbm.collisions.entropic.learned.paper_entropy_root_deq`.
    ``alpha`` is the DEQ state. The convolution stacks use ``GroupNorm`` ([@LaraBenitez2026, App. C]).
    The residual hint has gain ``1e10``. The Newton hint passes through ``tanh`` at gain
    ``1e3`` ([@LaraBenitez2026, Table 4]). The defaults are the paper's.
    """

    # The fixed-point solve and its gradient: the same fixed point at any of these.
    INTERFACE_EXEMPT: ClassVar[frozenset[str]] = (
        LearnedEntropicBGKCollision.INTERFACE_EXEMPT
        | {"deq_max_iterations", "deq_tol", "f_solver", "b_solver", "ift"}
    )

    reads_equilibrium = True

    # The method that selects this class in ``COLLISION_CONFIGS``, with its type.
    method: Literal["paper_entropy_root_deq"] = "paper_entropy_root_deq"
    # The model iterates on ``alpha`` itself, so there is no output to denormalize.
    denormalize_output: Literal[False] = False
    # The most iterations of each solve, forward and backward. The default is 18, as in
    # ``entropy_root_deq``. The ``deq`` type defaults to 30. The presets set the value.
    deq_max_iterations: int = Field(default=18, ge=1)
    # The stopping tolerance of the torchdeq solves, on the absolute residual norm of
    # each sample.
    deq_tol: float = Field(default=1e-3, gt=0.0)
    # The torchdeq forward solver: ``anderson``, ``broyden``, ``fixed_point_iter`` or
    # ``simple_fixed_point_iter``.
    f_solver: str = "broyden"
    # The torchdeq backward solver, from the same names.
    b_solver: str = "broyden"
    # Whether torchdeq differentiates the solution with the implicit function theorem.
    ift: bool = True
    hidden_dim: int = Field(default=64, ge=8, multiple_of=8)
    """
    The hidden dimension, a multiple of 8.

    The groups of the norms are ``min(4, hidden_dim // 4)``, and half that on the last,
    half-width layer.
    """
    # The number of layers of the update network, readout included.
    num_layers: int = Field(default=5, ge=3)
    # The activation after each convolution of the encoder and of the update network.
    activation: Literal["relu", "gelu", "silu", "tanh"] = "relu"
    residual_hint_gain: float = Field(default=1e10, gt=0.0)
    """The residual hint is ``sign(G) log(1 + gain |G|)``."""
    newton_hint_gain: float = Field(default=1e3, gt=0.0)
    """The Newton hint is ``tanh(gain * step)`` of the step clipped to ``[-1, 1]``."""
