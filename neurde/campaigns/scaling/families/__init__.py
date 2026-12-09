# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold the table of scaling families and the function that looks one up.

The families are the learned closure MLP and the stabilizer DEQ. The module re-exports the family
classes and the DEQ point helpers.

This is a separate file because the family modules import the interface from
``base.py``. The table that imports every family has to live above them.
"""

from __future__ import annotations

from typing import Any, Literal

from neurde.campaigns.scaling.families.base import ScalingFamily
from neurde.campaigns.scaling.families.learned_closure_mlp import (
    LearnedClosureMLPFamily,
)
from neurde.campaigns.scaling.families.stabilizer_deq import (
    DeqScalePoint,
    StabilizerDEQFamily,
    deq_layer_stack,
)
from neurde.simulation.flop_formulas import estimate_deq_forward_flops
from neurde.utils.validate import require_choice

FamilyName = Literal["learned_closure_mlp", "stabilizer_deq"]

_FAMILIES: dict[str, ScalingFamily[Any]] = {
    LearnedClosureMLPFamily.name: LearnedClosureMLPFamily(),
    StabilizerDEQFamily.name: StabilizerDEQFamily(),
}


def get_family(name: str | None = None) -> ScalingFamily[Any]:
    """
    Look up a scaling family by name.

    Args:
        name: The family name. ``None`` selects ``learned_closure_mlp``.

    Returns:
        The family.
    """
    key = name or LearnedClosureMLPFamily.name
    require_choice("scaling family", key, _FAMILIES, got=name)
    return _FAMILIES[key]


__all__ = [
    "DeqScalePoint",
    "FamilyName",
    "LearnedClosureMLPFamily",
    "ScalingFamily",
    "StabilizerDEQFamily",
    "deq_layer_stack",
    "estimate_deq_forward_flops",
    "get_family",
]
