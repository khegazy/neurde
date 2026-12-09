# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the ``initial_conditions`` models: the case block and the base of a group's keys.

The file is separate because each group's initializer subclasses InitialConditions, and
the loader validates the case block against that subclass. It holds both models so that
the two stages of the block sit together.

The case file carries the block as written (``CaseInitialConditions``, which accepts any
key). The group that paints it declares the keys it reads as a subclass of
:class:`InitialConditions`. A misspelled or unknown key is an error that names the case,
and so is a missing required key. A default lives in one place, the field, and not in a
``.get(key, default)`` at the read.

The base states the scalars that the library itself reads from the block, whichever
group paints it. A convection velocity can name one (``initial_conditions.velocity``).
Boundary and obstacle conditions fall back on the stated temperature and density. A
physics does not read the block for its reference state. It takes the reference state
from ``parameters.reference``.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class CaseInitialConditions(BaseModel):
    """
    The ``initial_conditions`` block of a case, as the case file states it.

    The block accepts any key, because the group says what a key means. The initializer
    of the group declares the keys it reads (an :class:`InitialConditions` subclass).
    The loader validates the block against that subclass when the case is painted.
    """

    model_config = ConfigDict(extra="allow")


class InitialConditions(BaseModel):
    """
    The scalars that every ``initial_conditions`` block can state.

    The class states these scalars and nothing else. Subclasses add their own keys.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)

    # The density, in the case's units. An LBM domain face that states no mass takes it
    # as its default.
    density: float | None = None
    # The temperature, in the case's units. An LBM Robin wall or pressure outlet that
    # states none takes it.
    temperature: float | None = None
    # The pressure, in the case's units. Its mean is ``p_ref`` of a weakly compressible
    # physics when the case authors none and the unit system is not lattice.
    pressure: float | None = None
    # A speed, in the case's units. The selector ``convection_velocity:
    # initial_conditions.velocity`` reads it, and so do the HIT, Taylor-Green and MHD
    # initializers.
    velocity: float | None = None
    # The still-water depth of a shallow-water case, in the case's units. An LBM domain
    # face that states no mass takes it as its default.
    height: float | None = None


__all__ = ["CaseInitialConditions", "InitialConditions"]
