# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Subtract a reference offset, with the ingestion-quality checks that go with it.

``units_norm`` imports it. The checks are the ingestion check and the cavitation check.
They were part of the normalization of the solver shell. They move here with the transform, so
a model that converts values still performs them.

An affine variable is recorded as a fluctuation about a reference level. The one
subtraction that creates it is where a badly-provenanced input shows itself. A
fluctuation at or below the resolution of the input dtype was destroyed before this code
saw it. Subtracting cannot bring it back, so that is an error and not a warning.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import overload

import torch
from torch import Tensor

from neurde.constants import (
    PRESSURE_FLUCTUATION_RESOLUTION_GUARD,
    PRESSURE_FLUCTUATION_WARN_RATIO,
)
from neurde.utils.tensor import dtype_eps

Report = Callable[[str, str, str], None]
"""
The callback that emits one warning, with the arguments variable, tag and message.

The pair ``(variable, tag)`` keys the warning, so a loop does not repeat it.
"""

NARROW = (torch.float16, torch.bfloat16, torch.float32)


@overload
def subtract_reference(
    value: Tensor, offset: float, *, key: str, report: Report
) -> Tensor: ...


@overload
def subtract_reference(
    value: float, offset: float, *, key: str, report: Report
) -> float: ...


def subtract_reference(
    value: Tensor | float, offset: float, *, key: str, report: Report
) -> Tensor | float:
    """
    Subtract a reference offset at full precision, with the provenance checks.

    A narrow input subtracts in float64 and casts back. The fluctuation can sit far
    below the absolute level, and the cast cannot add what the subtraction would
    otherwise lose. A narrow input gets a ``precision`` warning. A floating-point input
    raises ``ValueError`` if its fluctuation is destroyed (see
    ``_refuse_a_destroyed_fluctuation``). It gets a ``magnitude`` warning if the ratio
    of the rms fluctuation to the offset exceeds ``PRESSURE_FLUCTUATION_WARN_RATIO``.
    These are the ingestion checks.

    Args:
        value: The absolute value. A plain float is only subtracted.
        offset: The reference level, in the units of ``value``. It is not zero.
        key: The name of the variable, for the warnings and the error.
        report: The callback that emits a warning.

    Returns:
        ``value - offset``, of the same type and dtype as ``value``.
    """
    if not isinstance(value, Tensor):
        return value - offset

    narrow = value.is_floating_point() and value.dtype in NARROW
    if narrow:
        fluctuation = (value.double() - offset).to(value.dtype)
    else:
        fluctuation = value - offset

    rms = float(torch.sqrt(torch.mean(fluctuation.double() ** 2)))
    ratio = rms / abs(offset)
    if value.is_floating_point():
        _refuse_a_destroyed_fluctuation(value, ratio, key=key, narrow=narrow)
    if narrow:
        report(
            key,
            "precision",
            f"{key!r} arrived as {value.dtype} with a reference offset engaged. "
            "The fluctuation clears the resolution guard and the subtraction "
            "runs in float64, but re-exporting the source in float64 -- or "
            "supplying the fluctuation directly -- is safer.",
        )
    if ratio > PRESSURE_FLUCTUATION_WARN_RATIO:
        report(
            key,
            "magnitude",
            f"{key!r} fluctuation rms/|reference| = {ratio:.3g} exceeds "
            f"{PRESSURE_FLUCTUATION_WARN_RATIO}, which is not the O(Ma^2) "
            "fluctuation this regime expects. Check the reference (a "
            "transient-contaminated mean?) or the regime flag.",
        )
    return fluctuation


def _refuse_a_destroyed_fluctuation(
    value: Tensor, ratio: float, *, key: str, narrow: bool
) -> None:
    """
    Raise when the fluctuation is at or below one ulp of the reference level.

    Every float width can lose the signal this way, only at a different threshold, so
    this is not a narrow-input check. An exactly zero fluctuation in float64 is a
    uniform field on the reference, which is genuine quiescence, and the check takes it
    at face value. Below float64 that reading is not trustworthy, because a real
    fluctuation can round to a flat field.

    Args:
        value: The absolute value, which sets the dtype.
        ratio: The rms of the fluctuation divided by the absolute reference.
        key: The name of the variable, for the message.
        narrow: Whether the dtype of ``value`` is narrower than float64.

    Raises:
        ValueError: If ``ratio`` is at or below the resolution guard of the dtype.
    """
    guard = PRESSURE_FLUCTUATION_RESOLUTION_GUARD * dtype_eps(value.dtype)
    if not (ratio <= guard and (ratio > 0.0 or narrow)):
        return
    remedy = (
        "Re-export the source data in float64, or supply the fluctuation field directly"
        if narrow
        else "float64 is already the widest supported input, so re-exporting "
        "cannot help: supply the fluctuation field directly, or lower the "
        "reference level so the fluctuation clears one ulp of it"
    )
    raise ValueError(
        f"{key!r} arrived as {value.dtype} and its fluctuation "
        f"rms/|reference| = {ratio:.3g} is at or below the {value.dtype} "
        f"resolution guard ({PRESSURE_FLUCTUATION_RESOLUTION_GUARD:g} * eps = "
        f"{guard:.3g}). The fluctuation was destroyed at the source before this "
        f"code saw it, and the subtraction here cannot recover it. {remedy}"
    )


def check_cavitation(
    absolute: Tensor | float,
    *,
    key: str,
    vapor_pressure: float | None,
    fluid: str | None,
    report: Report,
) -> None:
    """
    Warn when a reconstructed absolute pressure falls below the fluid's vapor pressure.

    The check covers liquids only. ``vapor_pressure`` is ``None`` for gases, for a
    numeric density gauge and for lattice runs, and the check is skipped. Below the
    vapor pressure, the single-phase assumption breaks, and the run has left the
    validity envelope of the solver.

    Args:
        absolute: The reconstructed absolute value of the variable, in the units of the
            case.
        key: The name of the variable. Only a ``pressure`` is checked.
        vapor_pressure: The vapor pressure of the fluid, in the units of the case.
            ``None`` skips the check.
        fluid: The name of the fluid, for the warning.
        report: The callback that emits the warning.
    """
    if vapor_pressure is None:
        return
    if not isinstance(absolute, Tensor) or not absolute.is_floating_point():
        return
    if key.rsplit("/", 1)[-1] != "pressure":
        return
    lowest = float(absolute.min())
    if lowest >= vapor_pressure:
        return
    report(
        key,
        "cavitation",
        f"the reconstructed absolute {key!r} fell to {lowest:.6g}, below the "
        f"vapor pressure of {fluid!r} ({vapor_pressure:.6g}): incipient "
        "cavitation. The single-phase assumption is breaking and the run has "
        "left the solver's validity envelope.",
    )
