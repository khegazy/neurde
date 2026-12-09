# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Convert values between the unit system a case is written in and lattice units.

The conversion needs no model, so this file is separate from ``normalize``.
``Normalize`` imports it, and so do the solver, forcing, runtime and ``physics_schemes`` packages.

The map is affine: ``(value - offset) / factor``. The offset is the reference level that
a physics measures from, such as the ambient pressure. It exists so that a recorded
fluctuation is the fluctuation and not a small difference of large numbers.

A variable with no factor is dimensionless and passes through. A variable that the units
table does not know is an error and not a pass-through. An observable added without
declared units would otherwise be recorded unconverted, and nothing downstream could
tell.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from torch import Tensor

from neurde.normalization.offsets import Report, check_cavitation, subtract_reference
from neurde.units.table import Units


def _ignore(key: str, tag: str, message: str) -> None:
    """Drop a warning: the default for a conversion with nothing affine in it."""


class UnregisteredVariableError(KeyError):
    """A variable reached normalization without declaring its units."""


class DimensionlessConversionError(KeyError):
    """A caller asked to convert a quantity with no conversion factor."""


def conversion_factor(table: Units, name: str) -> float:
    """
    Return the case-to-lattice divisor of a quantity.

    :func:`convert_mapping` uses the same factor. The function fails loudly and does not
    scale by 1 silently. A name that the table does not declare raises the ``KeyError``
    of the table.

    Args:
        table: The units table of the run.
        name: The name of the quantity.

    Returns:
        The divisor that converts the quantity from the units of the case to lattice
        units.

    Raises:
        DimensionlessConversionError: If the quantity is dimensionless and has no
            factor.
    """
    entry = table[name]
    factor = entry.factor
    if factor is None:
        raise DimensionlessConversionError(
            f"{name!r} is dimensionless, so it has no conversion factor, and "
            "something asked to convert it. Either the name is wrong or the "
            "caller does not need a conversion here."
        )
    return factor


# Returns the type of `value`, which the arithmetic cannot express: `convert_mapping`
# keeps each value's own type through it.
def to_lattice(
    value: Tensor | float,
    *,
    factor: float,
    offset: float = 0.0,
    key: str,
    report: Report,
) -> Any:  # noqa: ANN401
    """
    Convert one value to lattice units: ``(value - offset) / factor``.

    Args:
        value: The value in the units of the case.
        factor: The divisor from the units of the case to lattice units.
        offset: The reference level, in the units of the case, subtracted first.
        key: The name of the variable, for the warnings.
        report: The callback that emits the ingestion warnings.

    Returns:
        The value in lattice units, of the same type as ``value``.
    """
    if offset:
        value = subtract_reference(value, offset, key=key, report=report)
    return value / factor


# See `to_lattice`.
def to_system(
    value: Tensor | float,
    *,
    factor: float,
    offset: float = 0.0,
    key: str,
    report: Report,
    vapor_pressure: float | None = None,
    fluid: str | None = None,
) -> Any:  # noqa: ANN401
    """
    Convert one lattice value back to case units: ``value * factor + offset``.

    A value whose factor is 1 and whose offset is 0, a case authored in lattice units,
    is returned as it is. A recorded snapshot is not copied again to be multiplied by
    one.

    Args:
        value: The value in lattice units.
        factor: The factor from lattice units to the units of the case.
        offset: The reference level, in the units of the case, added last.
        key: The name of the variable, for the warnings.
        report: The callback that emits the ingestion warnings.
        vapor_pressure: The vapor pressure of the fluid, in the units of the case. It
            enables the cavitation check of a pressure with an offset.
        fluid: The name of the fluid, for the cavitation warning.

    Returns:
        The value in the units of the case, of the same type as ``value``.
    """
    if factor == 1.0 and not offset:
        return value
    value = value * factor
    if not offset:
        return value
    absolute = value + offset
    check_cavitation(
        absolute,
        key=key,
        vapor_pressure=vapor_pressure,
        fluid=fluid,
        report=report,
    )
    return absolute


def convert_mapping[V: Tensor | float](
    values: Mapping[str, V],
    table: Units,
    *,
    inverse: bool = False,
    report: Report = _ignore,
    vapor_pressure: float | None = None,
    fluid: str | None = None,
) -> dict[str, V]:
    """
    Convert every value of a mapping by its own factor and offset.

    Dimensionless entries pass through untouched. The function returns a new mapping and
    does not edit one. An unconverted value and a converted one are different things,
    and they must not share a container mid-flight. A grouped path such as
    ``observables/density`` is looked up by its last segment.

    Args:
        values: The values by name, in lattice units or in the units of the case.
        table: The units table of the run.
        inverse: If False, convert to lattice units. If True, convert back to the units
            of the case.
        report: The callback that receives the ingestion-quality warnings of an affine
            variable. The default drops them. That suits a conversion with no offsets
            and not the one at the boundary of a run.
        vapor_pressure: The vapor pressure of the fluid, in the units of the case. It
            enables the cavitation check on the inverse conversion.
        fluid: The name of the fluid, for the cavitation warning.

    Returns:
        A new dict with the same keys and the converted values.

    Raises:
        UnregisteredVariableError: If a name is not in the units table.
    """
    out: dict[str, V] = {}
    for name, value in values.items():
        # A grouped path (`observables/density`) is keyed by its bare variable name.
        key = name.rsplit("/", 1)[-1]
        entry = table.get(key)
        if entry is None:
            raise UnregisteredVariableError(
                f"{key!r} is not in the units table. Declare its dimension on the "
                "contributor that introduces it -- None if it is a pure number -- so "
                "this fails here rather than recording it unconverted."
            )
        factor, offset = entry.factor, entry.offset
        if factor is None:
            out[name] = value
            continue
        if inverse:
            out[name] = to_system(
                value,
                factor=factor,
                offset=offset,
                key=name,
                report=report,
                vapor_pressure=vapor_pressure,
                fluid=fluid,
            )
        else:
            out[name] = to_lattice(
                value, factor=factor, offset=offset, key=name, report=report
            )
    return out


def convert_number(table: Units, name: str, value: float) -> float:
    """
    Convert one authored number from the units of the case to lattice units.

    A boundary value is read once at build time. It has no tensor to tag and no
    precision to take. The number stays a Python float, so a case in lattice units reads
    back exactly the number it states. :meth:`Normalize.scalar_to` makes a tensor of the
    run's precision instead. A name that the table does not know is an error, as it is in
    :func:`convert_mapping`.

    Args:
        table: The units table of the run.
        name: The name of the quantity in the table.
        value: The number in the units of the case.

    Returns:
        The number in lattice units.
    """
    return convert_mapping({name: value}, table)[name]
