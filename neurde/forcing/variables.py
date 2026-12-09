# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The fields that a forced step writes, declared once for both solver families.

A momentum source has two contributors, a forcing law and an immersed obstacle. It has
two consumers, the Lattice Boltzmann collide and the finite-volume half-force. It is one
name in the ``forcing`` partition, declared here, because it is an output. Something
downstream reads it, and what reads it is not what made it.

The LBM, the finite-volume solver and the physics modules share this file, and
``scripts/layering.py`` places it below ``neurde.physics_schemes``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from neurde.fields.variables.spec import VariableSpec, forcing_field

if TYPE_CHECKING:
    pass


def forcing_variables(D: int, *, owner: str = "forcing") -> tuple[VariableSpec, ...]:
    """
    Declare the two fields that a forced step writes.

    The declaration holds for every run and not only for a configured one. The table is
    sealed before the first step, and a name that nothing writes costs a row.

    Args:
        D: The number of spatial axes. The momentum source has this many components.
        owner: The contributor that declares the fields.

    Returns:
        The specs of ``momentum_source`` and ``energy_source``, in that order.
    """
    return (
        forcing_field("momentum_source", D, owner=owner, vector=True),
        forcing_field("energy_source", D, owner=owner),
    )


__all__ = ["forcing_variables"]
