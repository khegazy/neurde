# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define KBCClosedFormCollision, the config of the method ``closed_form``.

It registers with ``COLLISION_CONFIGS`` as ``("KBC", "closed_form")``. Each ``(type, method)`` has its
own module, so that the config tree mirrors the solver's ``collisions/`` tree.
"""

from __future__ import annotations

from typing import Literal

from pydantic import model_validator

from neurde.config.collisions.common.base_collision import (
    COLLISION_CONFIGS,
    NumericCollision,
)
from neurde.config.collisions.kbc.kbc import KBCCollision


@COLLISION_CONFIGS.register
class KBCClosedFormCollision(KBCCollision, NumericCollision):
    """
    The KBC collision whose ``gamma`` a closed-form rule sets.

    ``gamma`` is a rate in units of ``beta``. The collision relaxes with it the part of
    a departure outside the conserved moments and the shear stress. ``gamma = 2`` is
    BGK. ``1 / beta`` drops that part.
    """

    # The method that selects this class in ``COLLISION_CONFIGS``, with its type.
    method: Literal["closed_form"] = "closed_form"
    rule: Literal["entropic", "regularized"] = "entropic"
    """
    The rule that sets ``gamma``.

    ``"entropic"`` takes it from the entropy, per cell and step ([@Bosch2015, Eq. 39]). ``"regularized"`` fixes it at ``1 / beta``, the control
    of the paper.
    """
    bound: Literal["contraction"] | None = None
    """
    A bound on ``gamma`` for the entropic rule.

    ``"contraction"`` keeps ``0 <= beta gamma <= 2``. These are the rates at which the
    higher-order part is not amplified (``|1 - beta gamma| <= 1``). When unset,
    ``gamma`` stays as the paper has it.
    """

    @model_validator(mode="after")
    def _a_bound_is_for_the_entropic_rule(self) -> KBCClosedFormCollision:
        if self.rule == "regularized" and self.bound is not None:
            raise ValueError(
                "collision.bound bounds the entropic rule; the regularized rule is "
                "fixed at 1 / beta, which is inside any bound."
            )
        return self
