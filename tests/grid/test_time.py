# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/grid/time.py`: the time axis of a run.

`TimeAxis` is what `resolve_discretization` settled for time. A fixed axis has a step and a
duration; an adaptive one chooses its step as it goes, so it has none, and only it runs to
an end time.
"""

from __future__ import annotations

import pytest
from neurde.config.common.discretization import (
    DiscretizationConfig,
    resolve_discretization,
)
from neurde.grid import TimeAxis


def _resolved(
    spatial: dict[str, object], temporal: dict[str, object]
) -> DiscretizationConfig:
    return resolve_discretization(
        DiscretizationConfig.model_validate({"spatial": spatial, "temporal": temporal})
    )


def test_a_time_axis_holds_the_resolved_numbers() -> None:
    config = _resolved(
        {"grid": [8, 4], "resolution": 0.5, "unit": "m"},
        {"grid": 10, "resolution": 0.25, "unit": "s"},
    )
    time = TimeAxis.from_config(config)
    assert (time.steps, time.dt, time.duration) == (10, 0.25, 2.5)
    assert time.unit == "s"
    assert not time.adaptive
    assert time.fixed_dt == 0.25


def test_an_adaptive_axis_has_no_step() -> None:
    config = _resolved(
        {"grid": [8], "resolution": 0.5},
        {"type": "adaptive", "length": 2.0},
    )
    time = TimeAxis.from_config(config)
    assert time.adaptive
    assert time.dt is None
    assert time.duration == 2.0
    with pytest.raises(ValueError, match="no fixed step"):
        time.fixed_dt


def test_scaling_measures_the_duration_and_the_step_in_the_new_units() -> None:
    config = _resolved(
        {"grid": [8], "resolution": 0.5, "unit": "m"},
        {"grid": 10, "resolution": 0.25, "unit": "s"},
    )
    lattice = TimeAxis.from_config(config).scaled(time=0.25)
    assert lattice.dt == 1.0
    assert lattice.duration == 10.0
    assert lattice.steps == 10


def test_an_adaptive_axis_has_no_step_to_scale() -> None:
    """A CFL-driven axis chooses its step at run time; there is nothing to convert."""
    config = _resolved(
        {"grid": [8], "resolution": 0.5},
        {"type": "adaptive", "length": 2.0},
    )
    lattice = TimeAxis.from_config(config).scaled(time=0.25)
    assert lattice.dt is None
    assert lattice.duration == 8.0


@pytest.mark.parametrize(
    ("temporal", "end_time"),
    [
        pytest.param(
            {"type": "adaptive", "length": 0.2, "grid": 100, "unit": "-"},
            0.2,
            id="adaptive_to_a_time",
        ),
        pytest.param(
            {"type": "adaptive", "grid": 100, "unit": "-"}, None, id="adaptive_steps"
        ),
        pytest.param(
            {"type": "provided", "grid": 10, "resolution": 0.1, "unit": "-"},
            None,
            id="provided_has_a_duration_but_no_end_time",
        ),
    ],
)
def test_only_an_adaptive_axis_runs_to_an_end_time(
    temporal: dict[str, object], end_time: float | None
) -> None:
    """A fixed axis has a duration too (its steps times its step); that is not a time to
    run to."""
    time = TimeAxis.from_config(
        _resolved(
            {"type": "provided", "grid": [8], "length": [1.0], "resolution": 0.125},
            temporal,
        )
    )

    assert time.end_time == end_time
