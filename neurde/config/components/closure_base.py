# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define ClosureConfigBase, CLOSURE_CONFIGS and ClosureConfig, the closure block's type.

``ClosureConfigBase`` holds the fields every ``closure:`` block has. The registry
selects a closure config by ``type``. ``ClosureConfig`` is the annotation of a field
that holds a block. This file is separate so that closure.py and learned_closure.py register into
the registry, and learned_closure.py has a field of a closure block, without importing each
other.

A closure config is the ``closure:`` block of a population, and ``type`` names the model
that reads the rest of it. The built-in configs are in
:mod:`neurde.config.components.closure` and :mod:`neurde.config.components.learned_closure`. A
plugin registers its own with :data:`CLOSURE_CONFIGS`.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, BeforeValidator, ConfigDict, SerializeAsAny

from neurde.config.components.calculators import DistRef
from neurde.config.variants import Variants


class ClosureConfigBase(BaseModel):
    """
    The fields that every closure config has.

    They name the closure, the populations and observables it reads and the populations
    it writes. An unset input list reads nothing. An unset ``output_dists`` attaches no
    derived population.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: str
    """Which closure: the tag of the model that reads the block."""
    # The populations that the closure reads as features, as calculator references.
    # ``None`` reads none.
    input_dists: list[DistRef] | None = None
    # The observables that the closure reads as features, as calculator references.
    # ``all`` takes the core observables of the run. ``None`` reads none.
    input_observables: list[DistRef] | str | None = None
    # The derived populations, as calculator references such as ``neq``, that the
    # closure attaches after it writes its equilibrium. ``None`` attaches none.
    output_dists: list[DistRef] | None = None


CLOSURE_CONFIGS = Variants("closure", ClosureConfigBase)
"""The models a ``closure:`` block can be, by ``type``: a closure registers its own."""


def closure_named(value: object) -> ClosureConfigBase:
    """
    Validate a closure block, or a bare ``type`` that takes all its defaults.

    Args:
        value: A mapping with a ``type`` key, a closure config that is already built,
            or the ``type`` itself.

    Returns:
        The closure config that the ``type`` selects.
    """
    return CLOSURE_CONFIGS.validate(
        {"type": value} if isinstance(value, str) else value
    )


ClosureConfig = Annotated[
    SerializeAsAny[ClosureConfigBase], BeforeValidator(closure_named)
]
"""
A ``closure:`` block: the model its ``type`` selects among :data:`CLOSURE_CONFIGS`,
which the built-in ones fill and a plugin adds to.

The ``type`` alone stands for a block
that states nothing else.
"""
