# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Reference-state lookup: the ambient value of a reference quantity.

`reference_state` is the one rule for the ambient value of a reference quantity, such as
a density or a temperature. Groups do not each chain
``ref.get(name, yaml_ref.get(name, default))`` themselves. Six modules import it, among
them `ambient.py`, `shear_layer.py` and the case ``initialize.py`` files. `neurde.public`
lists it, so it stays at this path.
"""

from __future__ import annotations

from neurde.initialization.context import InitializeContext
from neurde.solver.base import KineticSolver


def reference_state(
    solver: KineticSolver,
    ctx: InitializeContext,
    name: str,
    *,
    stated: float | None = None,
    default: float | None = None,
) -> float:
    """
    Return the ambient value of a reference quantity from the first source that has one.

    The sources, in order:

    1. *stated*, what the initial conditions state, when the caller has it.
    2. The reference of the physics, as it resolved so far.
    3. The ``parameters.reference`` that the case authors.
    4. *default*.

    A quantity that none of them gives is an error. The message names where to state it.

    Args:
        solver: The solver of the run. Its physics holds the resolved parameters.
        ctx: The initialize context of the case. It holds the authored reference.
        name: The name of the reference quantity, such as ``density``.
        stated: The value that the initial conditions state. `None` means they state
            none.
        default: The value to use when no other source has one. `None` means none.

    Returns:
        The ambient value of the quantity.

    Raises:
        ValueError: If no source gives a value.
    """
    if stated is not None:
        return stated
    resolved = solver.physics.physics_parameters.tensor_by_name(name)
    if resolved is not None:
        return float(resolved)
    authored = ctx.physics_reference.get(name)
    if authored is not None:
        return float(authored)
    if default is not None:
        return default
    raise ValueError(
        f"case {ctx.case_id!r} needs a reference {name}: state it under "
        f"physics.parameters.reference.{name}"
    )
