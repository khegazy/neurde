# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The equilibrium dispatch and the heat capacity of the finite-volume populations.

``equilibrium_on_observables`` runs one equilibrium component on the observables of a step.
``nontranslational_capacity`` gives the heat capacity that the energy population carries
([@Kallikounis2022, Sec. II B, Eqs. 10-11]; [@Kallikounis2024]).

The equilibria themselves are the equilibrium closures of the physics.
``GradEquilibrium`` (``equilibrium_closures/numeric/grad.py``) is the closure that the
compressible physics declares. This file holds what the finite-volume solver, its walls and the
closures share, so that none of them imports another.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import torch

from neurde.fields import Fields
from neurde.normalization import SOLVER_UNITS

if TYPE_CHECKING:
    from neurde.utils.newton.warm_start import LambdaWarmStart

Tensor = torch.Tensor


def equilibrium_on_observables(
    equilibrium: Callable[..., Any],
    observables: Mapping[str, Tensor],
    *,
    key: str,
    fields: Fields | None = None,
    warm_start: str | LambdaWarmStart | None = None,
    context: str,
) -> Fields:
    """
    Run one equilibrium component on a scoped carrier cut from the observables.

    The component fills the carrier: ``dists[key]`` is its equilibrium. The equilibrium
    keeps its own warm-start regions, so nothing needs to be threaded back.

    Args:
        equilibrium: The equilibrium component. The function calls it as
            ``equilibrium(carrier, warm_start=warm_start)``.
        observables: The observables that the component reads, by name.
        key: The key of ``dists`` that the component must fill.
        fields: The live carrier that the observables were read from. The scoped carrier
            takes its unit and feature tags. Without it, the numbers are ones that the
            step just made, so they are in the frame that the step runs in.
        warm_start: The region that the equilibrium starts its solve from, or a one-off
            carry. ``None`` is a cold start.
        context: A label for the error message.

    Returns:
        The scoped carrier, with the equilibrium in ``dists[key]``.

    Raises:
        KeyError: If the component does not fill ``dists[key]``.
    """
    sub = Fields.ephemeral(
        dists={},
        mesoscopic={},
        observables=dict(observables),
        like=fields,
    )
    if fields is None:
        sub.tagged(units=SOLVER_UNITS, normalization_type="none")
    equilibrium(sub, warm_start=warm_start)
    if key not in sub.dists:
        raise KeyError(f"{context}: equilibrium did not populate dists[{key!r}]")
    return sub


def nontranslational_capacity(Cv: float | Tensor, D: float) -> float | Tensor:
    """
    Return ``C_v - D/2``, the heat capacity that the energy population ``g`` carries.

    The population ``g`` holds the energy that is not translational (the split 9c of
    [@Hosseini2024, Eq. 9c]). Its equilibrium and its response to a source therefore
    see the capacity of the internal degrees of freedom and not ``C_v``. ``D/2`` of
    ``C_v`` is already in the kinetic energy ``sum |v|^2 f / 2``.

    Args:
        Cv: The heat capacity ``C_v``.
        D: The dimension of the velocity set that ``g`` lives on.

    Returns:
        The capacity of the internal degrees of freedom.
    """
    return Cv - 0.5 * D
