# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``require_choice`` check that a value is one of the allowed choices.

Config, IO, campaigns and solvers share the one error message, so the check sits in the
lowest layer.
"""

from __future__ import annotations

from collections.abc import Collection


def require_choice[T](
    name: str,
    value: T,
    allowed: Collection[T],
    *,
    got: object | None = None,
) -> T:
    """
    Return a value that is one of the allowed choices.

    Args:
        name: The label of the option, shown in the error message.
        value: The value to check.
        allowed: The allowed choices.
        got: The value shown in the error in place of *value*, such as the input before
            normalization when *value* is a lowercased form. Default *value*.

    Returns:
        *value*.

    Raises:
        ValueError: If *value* is not in *allowed*. The message lists the sorted
            choices.
    """
    if value in allowed:
        return value
    try:
        # Whether the choices can be ordered is known only at run time (the except).
        options = sorted(allowed)  # ty: ignore[invalid-argument-type]
    except TypeError:
        options = sorted(allowed, key=repr)
    display = value if got is None else got
    raise ValueError(f"{name} must be one of {options}; got {display!r}")
