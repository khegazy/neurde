# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The base of a record that the context measures in two unit systems.

A `Framed` record is the grid, the time axis or the physics parameters. The case states
the record in its own units. While the normalization bracket is open, the solver reads
the same record in lattice units. The conversion divides, and division has no exact
inverse in floating point: `(x / C) * C` can differ from `x` by one unit in the last
place. In `bfloat16` that unit is 0.8 % of the value. So a converted record keeps the
record that it came from. The way back is that record and not a multiplication.

The base is a file of its own because three packages need it: `neurde.grid` and
`neurde.physics_schemes.base` need the rule, and neither may import the other. It sits in
the lowest layer, so both can import it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Self


@dataclass(frozen=True, slots=True)
class Framed:
    """
    A record that is stated in the case's units and can be converted from them.

    The base adds one member to its subclass: the record that it was converted from. The
    subclass is a frozen dataclass. A conversion calls `as_converted` with the numbers
    that change.

    Args:
        converted_from: The record in the case's units that this one was converted from.
            None for a record that is in the case's units. A `replace` of a record gives
            None, so a changed record is a new statement in the case's units.
    """

    converted_from: Self | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    def case(self) -> Self:
        """The record in the case's units: what this converted from, or itself."""
        return self if self.converted_from is None else self.converted_from

    @property
    def is_converted(self) -> bool:
        """Whether this record was converted from a record in the case's units."""
        return self.converted_from is not None

    def as_converted(self, **changes: Any) -> Self:  # noqa: ANN401
        """
        Return this record with the converted numbers, tied to its case record.

        A record that is already converted keeps the record that it came from. So the
        conversion of a converted record also goes back to the case's record exactly.

        Args:
            **changes: The converted fields, by name.

        Returns:
            The new record. Its `case` is the `case` of this record.
        """
        converted = replace(self, **changes)
        object.__setattr__(converted, "converted_from", self.case)
        return converted
