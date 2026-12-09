# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Resolve a ``convection_velocity`` selector to a physical scalar speed.

The module sits in ``neurde.units`` because ``neurde.runtime.hydra.case_physics`` (compose
time) and ``neurde.solver.base.convection_reference`` (run time) both call it, and
``neurde.units`` sits below both.

Case initial and boundary condition names resolve at compose time, as part of the config
resolution. The solver builds the physics, so what remains for it is three things. The
first is the deferred names that appear in ``parameters`` or ``reference`` after derive,
for example ``velocity_init`` and ``celerity``. The second is the numeric literals. The
third is the wave-speed fallback of the physics. :func:`resolve_convection_speed`
handles them. See ``docs/units/time-channels.qmd`` ("Time channels").
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping
from typing import Any

import torch

from neurde.utils.dict_utils import find_key_nested, get_by_path

__all__ = [
    "lookup_convection_velocity_name",
    "resolve_convection_speed",
    "resolve_physics_convection_velocity_at_compose",
]

# Dotted roots that must resolve at compose (case bags are not passed to physics).
_COMPOSE_REQUIRED_ROOTS = frozenset({"initial_conditions", "boundary_conditions"})


def _as_scalar_speed(name: str, hit: torch.Tensor | float | str) -> float:
    if torch.is_tensor(hit):
        if hit.numel() != 1:
            raise ValueError(
                f"convection_velocity name '{name}' resolved to a non-scalar "
                f"of shape {tuple(hit.shape)}; the convection reference "
                "must be a single speed."
            )
        return float(hit.reshape(-1)[0].double())
    try:
        return float(hit)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"convection_velocity name '{name}' resolved to "
            f"{type(hit).__name__}, which is not a scalar speed."
        ) from exc


def lookup_convection_velocity_name(
    name: str,
    *,
    parameters: Mapping[str, Any],
    reference: Mapping[str, Any] | None = None,
    case_initial_conditions: Mapping[str, Any] | None = None,
    boundary_conditions: Mapping[str, Any] | None = None,
    required: bool = True,
) -> float | None:
    """
    Resolve a convection-velocity name to a physical scalar speed.

    A bare name takes the first hit of ``parameters``, the case initial conditions and
    ``reference``, in that order. A one-part name then gets a deep search of
    ``boundary_conditions``. A dotted path can root at ``initial_conditions``,
    ``boundary_conditions`` or ``reference``. A hit must be a scalar. A tensor of more
    than one element, or a value that is not a number, raises ``ValueError``.

    Args:
        name: A bare key or a dotted path.
        parameters: The physics parameters, searched first for a bare name.
        reference: The ``reference`` block of the physics, or None when there is none.
        case_initial_conditions: The authored initial conditions of the case, or None
            when the physics does not see them.
        boundary_conditions: The boundary conditions of the case, or None when the
            physics does not see them.
        required: If True, a name with no hit raises. If False, it returns None.

    Returns:
        The speed in physical units, or None when the name has no hit and ``required``
        is False.

    Raises:
        KeyError: If the name has no hit and ``required`` is True.
    """
    tokens = tuple(name.split("."))
    case_ic = case_initial_conditions
    hit: Any = None

    if tokens and tokens[0] == "initial_conditions" and len(tokens) > 1:
        hit = get_by_path(case_ic, tokens[1:])
    elif tokens and tokens[0] == "boundary_conditions" and len(tokens) > 1:
        hit = get_by_path(boundary_conditions, tokens[1:])
    elif tokens and tokens[0] == "reference" and len(tokens) > 1:
        hit = get_by_path(reference, tokens[1:])
    else:
        hit = get_by_path(parameters, tokens)
        if hit is None:
            hit = get_by_path(case_ic, tokens)
        if hit is None:
            hit = get_by_path(reference, tokens)
        if hit is None and len(tokens) == 1:
            hit = find_key_nested(boundary_conditions, tokens[0])

    if hit is None:
        if not required:
            return None
        available = sorted(k for k, v in parameters.items() if not isinstance(v, dict))
        ic_keys = sorted(case_ic or {})
        raise KeyError(
            f"convection_velocity name '{name}' was not found. Searched "
            f"physics.parameters {available}, initial_conditions {ic_keys}, "
            "reference, and the boundary_conditions block. Use a dotted path "
            "(e.g. 'initial_conditions.velocity') or a numeric value."
        )

    return _as_scalar_speed(name, hit)


def resolve_convection_speed(
    selector: str | float | None,
    *,
    parameters: Mapping[str, Any],
    reference: Mapping[str, Any],
    default: Callable[[], float | None],
) -> float | None:
    """
    Resolve the physical reference speed that a run's convective time uses.

    The function returns ``None`` when the run has no such speed. *selector* is the
    authored ``convection_velocity``, a number or a name that the function looks up in
    *parameters* and *reference*. When it is unset, the speed is ``velocity_init`` where
    the physics has a positive one. Otherwise it is *default*, the reference wave speed
    of the physics. A name that is not found raises ``KeyError``. A resolved speed must
    be positive.

    Args:
        selector: A number, a name, or None for ``velocity_init`` and then the default.
        parameters: The physics parameters.
        reference: The ``reference`` block of the physics.
        default: A callable that returns the reference wave speed of the physics, or
            None when it has none.

    Returns:
        The speed in physical units, or None when the selector is unset and the default
        returns None.

    Raises:
        ValueError: If a name does not resolve, or if the resolved speed is not
            positive.
    """
    if selector is None:
        speed = lookup_convection_velocity_name(
            "velocity_init", parameters=parameters, reference=reference, required=False
        )
        if speed is None or speed <= 0:
            speed = default()
            if speed is None:
                return None
    elif isinstance(selector, str):
        speed = lookup_convection_velocity_name(
            selector, parameters=parameters, reference=reference, required=True
        )
        if speed is None:
            raise ValueError(
                f"convection_velocity selector {selector!r} did not resolve"
            )
    else:
        speed = selector
    if speed <= 0:
        raise ValueError(
            f"convection_velocity resolved to {speed!r}; the convection "
            "reference speed must be a positive scalar."
        )
    return speed


def _compose_must_resolve(selector: str) -> bool:
    """True when the selector roots in case IC/BC (physics never sees those bags)."""
    root = selector.split(".", 1)[0]
    return root in _COMPOSE_REQUIRED_ROOTS


def resolve_physics_convection_velocity_at_compose(
    physics: MutableMapping[str, Any],
    *,
    case_initial_conditions: Mapping[str, Any] | None,
    boundary_conditions: Mapping[str, Any] | None,
) -> None:
    """
    Replace a named ``convection_velocity`` with a float where it resolves.

    The function edits ``physics["parameters"]`` in place. A name that roots in the case
    initial or boundary conditions must resolve here. A bare name that only appears
    after the physics derive, for example ``velocity_init`` or ``celerity``, stays a
    string for :func:`resolve_convection_speed`.

    Args:
        physics: The physics mapping. Its ``parameters`` entry is edited in place.
        case_initial_conditions: The authored initial conditions of the case, or None.
        boundary_conditions: The authored boundary conditions of the case, or None.

    Raises:
        KeyError: If a name rooted at ``initial_conditions`` or ``boundary_conditions``
            does not resolve.
    """
    sp = physics.get("parameters")
    if not isinstance(sp, MutableMapping):
        return
    selector = sp.get("convection_velocity")
    if not isinstance(selector, str):
        return
    ref = sp.get("reference")
    reference = ref if isinstance(ref, Mapping) else None
    try:
        value = lookup_convection_velocity_name(
            selector,
            parameters=sp,
            reference=reference,
            case_initial_conditions=case_initial_conditions,
            boundary_conditions=boundary_conditions,
            required=True,
        )
    except KeyError:
        if _compose_must_resolve(selector):
            raise
        return
    sp["convection_velocity"] = value
