# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/simulation/metrics.py`: how a metric value and a component's pairs are
printed."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import pytest
import torch
from neurde.simulation.metrics import (
    MetricKinds,
    MetricsAccumulator,
    StepSample,
    format_item_lines,
    format_metric_value,
)
from neurde.simulation.statistics import SolverStepStats, StabilizerStepStats


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (20.0, "20"),
        (7.0, "7"),
        (0.0, "0"),
        (19.7838, "19.7838"),
        (0.1681, "0.1681"),
        (4207.0, "4207"),
        (150.5, "150.5"),
    ],
)
def test_an_integer_valued_metric_is_printed_without_a_fraction(
    value: float, text: str
) -> None:
    assert format_metric_value(value) == text


def test_a_solve_sample_prints_its_pairs_on_the_console() -> None:
    sample = SolverStepStats(iter_max=20.0, sample_count=7)
    lines = format_item_lines(
        "lbm.entropic",
        sample.tracker_scalars().items(),
        SolverStepStats.kinds,
    )
    body = " ".join(lines[1:])
    assert "sample_count=7" in body
    assert "iter_max=20" in body


def test_a_component_with_nothing_in_its_window_says_so() -> None:
    acc = MetricsAccumulator(SolverStepStats.kinds)

    assert acc.format_console_lines("lbm.entropic") == [
        "lbm.entropic: no step diagnostics"
    ]


def test_a_share_is_written_as_a_percentage_whichever_way_it_is_reduced() -> None:
    acc = MetricsAccumulator(StabilizerStepStats.kinds)
    acc.update(StabilizerStepStats(eps_mean=0.5, active_frac=0.25))

    assert "active_frac=25.00%" in " ".join(acc.format_console_lines("lbm.stabilizer"))
    summary = " ".join(acc.format_summary_lines("lbm.stabilizer"))
    assert "active_frac_avg=25.00%" in summary
    assert "active_frac_max=25.00%" in summary
    assert "eps_mean_avg=0.5000" in summary


def test_the_summary_lists_the_totals_and_maxima_as_well_as_the_means() -> None:
    acc = MetricsAccumulator(SolverStepStats.kinds)
    acc.update(SolverStepStats(iter_max=12.0, sample_count=100, iter_mean=2.0))
    acc.update(SolverStepStats(iter_max=20.0, sample_count=200, iter_mean=4.0))

    lines = acc.format_summary_lines("lbm.entropic")

    assert lines[:2] == ["summary lbm.entropic", "steps=2"]
    body = " ".join(lines[2:])
    assert "sample_count=300" in body
    assert "iter_max=20" in body
    assert "iter_mean_avg=3" in body


def test_a_sample_reports_the_numbers_that_are_set() -> None:
    @dataclass(frozen=True)
    class Partial(StepSample):
        peak: float | None = None
        count: float | None = None
        kinds: ClassVar[MetricKinds] = MetricKinds(totals=frozenset({"count"}))

    assert Partial(peak=8.0, count=None).tracker_scalars() == {"peak": 8.0}


def test_a_pending_sample_resolves_its_device_vector_into_its_fields() -> None:
    pending = StabilizerStepStats.pending(torch.tensor([0.1, 0.2, 0.3, 0.4]))

    sample = pending.resolve(pending.values.tolist())

    assert isinstance(sample, StabilizerStepStats)
    assert sample.eps_max == pytest.approx(0.2)
    assert sample.saturated_frac == pytest.approx(0.4)
