# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/normalization/offsets.py`: the ingestion checks that ride along with an affine
variable, and what the refusal of a destroyed fluctuation tells the user.

A variable recorded as a fluctuation about a reference level is where a badly
provenanced input shows itself, and the subtraction that creates the fluctuation is the
only place to catch it. The guard (healthy input untouched, destroyed input refused,
narrow input warned, cavitation) is checked here on its own terms rather than through a
solver; the remediation text is width-aware.
"""

from __future__ import annotations

import pytest
import torch
from neurde.constants import (
    PRESSURE_FLUCTUATION_RESOLUTION_GUARD,
    PRESSURE_FLUCTUATION_WARN_RATIO,
)
from neurde.normalization.offsets import check_cavitation, subtract_reference

REFERENCE = 1.0e5


def _ignore(key: str, tag: str, message: str) -> None:
    del key, tag, message


def test_float64_refusal_does_not_advise_re_exporting_in_float64() -> None:
    """
    The remediation is width-aware.

    Telling a float64 user to "re-export in float64" is useless advice, so the message
    routes them to the fluctuation field or a lower reference instead.
    """
    value = REFERENCE + 1.0e-11 * torch.tensor([1.0, -1.0], dtype=torch.float64)

    with pytest.raises(ValueError, match="widest supported input") as refusal:
        subtract_reference(value, REFERENCE, key="pressure", report=_ignore)

    assert "Re-export the source data in float64" not in str(refusal.value)


def test_float32_refusal_advises_re_exporting_in_float64() -> None:
    value = (REFERENCE + 0.1 * torch.tensor([1.0, -1.0])).to(torch.float32)

    with pytest.raises(ValueError, match="Re-export the source data in float64"):
        subtract_reference(value, REFERENCE, key="pressure", report=_ignore)


def collector():
    """A report sink that keeps what it was told."""
    seen: list[tuple[str, str]] = []
    return seen, lambda key, tag, message: seen.append((key, tag))


def test_a_healthy_fluctuation_passes_untouched() -> None:
    seen, report = collector()
    value = REFERENCE + torch.tensor([1.0, -1.0, 2.0], dtype=torch.float64)
    out = subtract_reference(value, REFERENCE, key="pressure", report=report)
    assert torch.allclose(out, torch.tensor([1.0, -1.0, 2.0], dtype=torch.float64))
    assert seen == []


def test_a_destroyed_fluctuation_is_refused_not_warned() -> None:
    """One ulp of the reference is the floor; below it there is nothing to recover."""
    seen, report = collector()
    eps = torch.finfo(torch.float64).eps
    tiny = REFERENCE * eps * PRESSURE_FLUCTUATION_RESOLUTION_GUARD / 10
    value = REFERENCE + torch.tensor([tiny, -tiny], dtype=torch.float64)
    with pytest.raises(ValueError, match="destroyed at the source"):
        subtract_reference(value, REFERENCE, key="pressure", report=report)


def test_float64_takes_an_exactly_flat_field_at_face_value() -> None:
    """A uniform field on the reference is quiescence, not a lost signal."""
    seen, report = collector()
    value = torch.full((4,), REFERENCE, dtype=torch.float64)
    out = subtract_reference(value, REFERENCE, key="pressure", report=report)
    assert torch.count_nonzero(out) == 0
    assert seen == []


def test_a_narrow_input_is_refused_even_when_it_reads_flat() -> None:
    """Below float64 a flat field can be a real fluctuation that rounded away."""
    _, report = collector()
    value = torch.full((4,), REFERENCE, dtype=torch.float32)
    with pytest.raises(ValueError, match="resolution guard"):
        subtract_reference(value, REFERENCE, key="pressure", report=report)


def test_a_narrow_input_that_survives_is_warned_about() -> None:
    seen, report = collector()
    value = REFERENCE + torch.tensor([50.0, -50.0], dtype=torch.float32)
    subtract_reference(value, REFERENCE, key="pressure", report=report)
    assert ("pressure", "precision") in seen


def test_too_large_a_fluctuation_is_warned_about() -> None:
    """Above the warn ratio this is not the O(Ma^2) fluctuation the regime expects."""
    seen, report = collector()
    big = REFERENCE * PRESSURE_FLUCTUATION_WARN_RATIO * 10
    value = REFERENCE + torch.tensor([big, -big], dtype=torch.float64)
    subtract_reference(value, REFERENCE, key="pressure", report=report)
    assert ("pressure", "magnitude") in seen


def test_cavitation_warns_only_below_the_vapor_pressure() -> None:
    seen, report = collector()
    above = torch.tensor([3000.0, 4000.0], dtype=torch.float64)
    check_cavitation(
        above, key="pressure", vapor_pressure=2340.0, fluid="water", report=report
    )
    assert seen == []
    below = torch.tensor([3000.0, 100.0], dtype=torch.float64)
    check_cavitation(
        below, key="pressure", vapor_pressure=2340.0, fluid="water", report=report
    )
    assert ("pressure", "cavitation") in seen


def test_cavitation_is_skipped_without_a_liquid() -> None:
    """A gas, a numeric density gauge and a lattice run all resolve to no vapor
    pressure."""
    seen, report = collector()
    check_cavitation(
        torch.tensor([-1.0]),
        key="pressure",
        vapor_pressure=None,
        fluid=None,
        report=report,
    )
    assert seen == []
