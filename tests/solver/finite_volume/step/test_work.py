# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The finite-volume solver's working set (`FiniteVolumeStepWork`) and its checkpoint.

The serializer this replaces kept 8 of `StepScratch`'s 21 fields and dropped 12,
`old_temperature` among them while keeping `old_velocity`, and the trapezoid
corrector's `S^n` with them.
A forced or thermal run resumed from such a payload continued from a state it was never
in, silently. These tests hold the field coverage, so a field added to `StepScratch` and
not carried by the checkpoint fails rather than disappears.
"""

from __future__ import annotations

from dataclasses import fields as dataclass_fields

import pytest
import torch
from neurde.solver.finite_volume.step.step_scratch import StepScratch
from neurde.solver.finite_volume.step.work import FiniteVolumeStepWork


def populated_scratch() -> StepScratch:
    """
    A scratch with every field set to something distinguishable from its default.

    The value is chosen by the field's declared type, so a field of a type this does
    not know fails here: a new field has to be given a value, and with it a round trip.
    """
    scratch = StepScratch()
    for index, field in enumerate(dataclass_fields(StepScratch)):
        match str(field.type):
            case "Tensor | None":
                value: object = torch.full((2, 2), float(index + 1))
            case "float | None":
                value = 0.25
            case "bool":
                value = not field.default
            case "Mapping[str, Tensor] | None":
                value = {
                    "ft": torch.full((2, 2), float(index + 1)),
                    "gt": torch.full((2, 2), float(index + 2)),
                }
            case other:
                pytest.fail(f"StepScratch.{field.name}: no test value for type {other}")
        setattr(scratch, field.name, value)
    return scratch


def test_a_checkpoint_round_trip_keeps_every_scratch_field() -> None:
    scratch = populated_scratch()
    payload = FiniteVolumeStepWork(scratch=scratch).checkpoint_state()
    assert payload is not None

    restored = FiniteVolumeStepWork()
    restored.load_checkpoint_state(payload)

    assert restored.scratch is not None
    for field in dataclass_fields(StepScratch):
        expected = getattr(scratch, field.name)
        actual = getattr(restored.scratch, field.name)
        if isinstance(expected, torch.Tensor):
            assert actual is not None, f"{field.name} was dropped by the round trip"
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        elif isinstance(expected, dict):
            assert actual.keys() == expected.keys()
            for key in expected:
                assert torch.equal(actual[key], expected[key]), (field.name, key)
        else:
            assert actual == expected, field.name


def test_an_empty_work_object_writes_no_section() -> None:
    assert FiniteVolumeStepWork().checkpoint_state() is None
