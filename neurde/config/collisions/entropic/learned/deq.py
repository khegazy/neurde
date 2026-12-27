# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define EntropicDEQCollision, the config of the method ``deq``.

It registers with ``COLLISION_CONFIGS`` as ``("entropic", "deq")``. Each ``(type, method)`` has its
own module, so that the config tree mirrors the solver's ``collisions/`` tree.
"""

from __future__ import annotations

from typing import ClassVar, Literal

from neurde.config.collisions.common.base_collision import COLLISION_CONFIGS
from neurde.config.collisions.entropic.entropic import LearnedEntropicBGKCollision


@COLLISION_CONFIGS.register
class EntropicDEQCollision(LearnedEntropicBGKCollision):
    """The learned entropic collision that finds ``alpha`` as a DEQ fixed point."""

    # The fixed-point solve: the same fixed point at any of these.
    INTERFACE_EXEMPT: ClassVar[frozenset[str]] = (
        LearnedEntropicBGKCollision.INTERFACE_EXEMPT
        | {
            "step_size",
            "deq_max_iterations",
            "deq_tol",
            "f_solver",
            "b_solver",
        }
    )

    reads_equilibrium = True

    # The method that selects this class in ``COLLISION_CONFIGS``, with its type.
    method: Literal["deq"] = "deq"
    # The model iterates on ``alpha`` itself, so there is no output to denormalize.
    denormalize_output: Literal[False] = False
    # The widths of the pointwise convolutions of the update network, input first and
    # output last. A ``-1`` stands for the feature channels plus 3, the channels of
    # ``alpha - 2`` and the two hints.
    layer_widths: list[int]
    # The activation between layers. The last layer always uses ``tanh``.
    activation: Literal["relu", "gelu", "silu", "tanh"] = "relu"
    # The weight of the network prediction in the blend ``(1 - step_size) alpha +
    # step_size prediction``. It lies in ``(0, 1]``.
    step_size: float = 0.1
    # The most iterations of each solve, forward and backward. ``None`` means 30. The
    # two entropy-root types default to 18. The defaults differ and the presets set the
    # value.
    deq_max_iterations: int | None = None
    # The stopping tolerance of the torchdeq solves, on the absolute residual norm of
    # each sample. ``None`` means 1e-3.
    deq_tol: float | None = None
    # The torchdeq forward solver: ``anderson``, ``broyden``, ``fixed_point_iter`` or
    # ``simple_fixed_point_iter``. ``None`` means ``anderson``.
    f_solver: str | None = None
    # The torchdeq backward solver, from the same names. ``None`` means ``anderson``.
    b_solver: str | None = None
