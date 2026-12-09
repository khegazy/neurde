# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Sum the momentum and energy source dictionaries of several providers.

``merge_continuum_sources`` refuses any other key and any shape mismatch. The ``sum``
law and the finite-volume forcing staging both call it. It sits beside ``sources.py`` and not
inside either caller, so neither caller imports the other.
"""

from __future__ import annotations

from torch import Tensor


def merge_continuum_sources(
    *parts: dict[str, Tensor] | None,
) -> dict[str, Tensor]:
    """
    Sum the source tensors of several providers by key.

    A key that only one part holds returns the tensor of that part, not a copy.

    Args:
        *parts: Source dictionaries keyed by ``momentum`` or ``energy``. A part that is
            ``None`` or empty is skipped.

    Returns:
        One dictionary with the sum of the tensors of each key.

    Raises:
        NotImplementedError: If a part holds a key other than ``momentum`` or
            ``energy``.
        ValueError: If two tensors of one key differ in shape.
    """
    merged: dict[str, Tensor] = {}
    for part in parts:
        if not part:
            continue
        for key, value in part.items():
            if key not in ("momentum", "energy"):
                raise NotImplementedError(
                    f"finite-volume observable application supports 'momentum' and 'energy'; "
                    f"got {key!r}"
                )
            total = merged.get(key)
            if total is None:
                merged[key] = value
            elif total.shape != value.shape:
                raise ValueError(
                    f"cannot merge source tensors with shapes {tuple(total.shape)} "
                    f"and {tuple(value.shape)}"
                )
            else:
                merged[key] = total + value
    return merged


__all__ = ["merge_continuum_sources"]
