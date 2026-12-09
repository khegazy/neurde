# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/units/framed.py`: a converted record keeps the record it came from.

Division has no exact inverse, so the way back to the case's units is the stored record.
The tests use a record of one tensor in `bfloat16`, where one unit in the last place is
0.8 % of the value.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from neurde.units.framed import Framed

FACTOR = 0.0173


@dataclass(frozen=True, slots=True)
class Speed(Framed):
    """One stated speed, in whichever units the record is."""

    value: torch.Tensor

    def converted(self) -> Speed:
        """Divide the speed by the factor of the test."""
        return self.as_converted(value=self.value / FACTOR)


@dataclass(frozen=True, slots=True)
class Length(Framed):
    """One stated length, in whichever units the record is."""

    value: float


def an_inexact_speed() -> Speed:
    """A `bfloat16` speed that a product does not bring back."""
    for step in range(1, 256):
        speed = Speed(torch.tensor(step / 16, dtype=torch.bfloat16))
        if not torch.equal(speed.converted().value * FACTOR, speed.value):
            return speed
    raise AssertionError("every value came back; the test would prove nothing")


def test_a_product_does_not_undo_the_division_but_the_case_does() -> None:
    authored = an_inexact_speed()
    moved = authored.converted()
    assert not torch.equal(moved.value * FACTOR, authored.value)
    assert moved.case is authored
    assert torch.equal(moved.case.value, authored.value)


def test_a_record_in_the_case_s_units_is_its_own_case() -> None:
    authored = an_inexact_speed()
    assert authored.case is authored
    assert not authored.is_converted
    assert authored.converted().is_converted


def test_a_converted_record_converted_again_still_goes_back_to_the_case() -> None:
    authored = an_inexact_speed()
    assert authored.converted().converted().case is authored


def test_a_changed_record_is_a_new_statement_in_the_case_s_units() -> None:
    moved = an_inexact_speed().converted()
    changed = replace(moved, value=torch.tensor(1.0))
    assert not changed.is_converted
    assert changed.case is changed


def test_the_record_it_came_from_is_not_part_of_its_equality_or_its_text() -> None:
    authored = Length(2.0)
    moved = authored.as_converted(value=2.0)
    assert moved.is_converted
    assert moved == authored
    assert "converted_from" not in repr(moved)
