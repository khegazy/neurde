# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/simulation/statistics.py`: typed component metrics on SimulationStatistics."""

from __future__ import annotations

import pytest
import torch
from neurde.simulation.metrics import MetricsAccumulator, PendingSample
from neurde.simulation.statistics import (
    PENDING_LIMIT,
    CollisionStepStats,
    SimulationStatistics,
    SolverStepStats,
    iter_stats_on_device,
)
from neurde.solver.finite_volume.diagnostics.step_metrics import (
    FiniteVolumeStepMetrics,
)


def test_record_finite_volume_step_round_trip() -> None:
    stats = SimulationStatistics(log_every_n=10)
    stats.record("finite_volume.step", FiniteVolumeStepMetrics(dt=1e-3, cfl=0.2))
    lines = stats.to_log_lines("finite_volume.step")
    assert lines[0] == "step"
    assert "dt=0.0010" in lines[1]
    assert "cfl=0.2" in " ".join(lines)


def test_the_finite_volume_step_is_for_the_trackers_not_the_console() -> None:
    """Its `dt` and CFL are on the heartbeat's `[finite_volume]` line."""
    stats = SimulationStatistics(log_every_n=5)
    stats.record("finite_volume.step", FiniteVolumeStepMetrics(dt=1e-3, cfl=0.2))
    stats.record("lbm.entropic", SolverStepStats(iter_mean=2.0))

    assert stats.console_components() == ["lbm.entropic"]
    assert "sim_stats/finite_volume.step/dt" in stats.to_tracker_metrics()


def test_logged_components_unions_nr_scalar_collision_and_finite_volume() -> None:
    stats = SimulationStatistics(log_every_n=5)
    stats.record("lbm.entropic", SolverStepStats(iter_mean=2.0))
    stats.record("finite_volume.step", FiniteVolumeStepMetrics(dt=1e-3, cfl=0.2))
    stats.record("lbm.collision", CollisionStepStats(eps_mean=0.1))
    assert set(stats.logged_components()) == {
        "lbm.entropic",
        "finite_volume.step",
        "lbm.collision",
    }


def test_to_tracker_metrics_flattens_the_window() -> None:
    stats = SimulationStatistics(log_every_n=5)
    stats.record("lbm.entropic", SolverStepStats(iter_mean=2.5, sample_count=4))
    stats.record("finite_volume.step", FiniteVolumeStepMetrics(dt=1e-3, cfl=0.2))
    stats.record("lbm.collision", CollisionStepStats(eps_max=8.0))
    metrics = stats.to_tracker_metrics()
    assert metrics["sim_stats/lbm.entropic/iter_mean"] == 2.5
    assert metrics["sim_stats/lbm.entropic/sample_count"] == 4.0
    assert metrics["sim_stats/finite_volume.step/dt"] == 1e-3
    assert metrics["sim_stats/finite_volume.step/cfl"] == 0.2
    assert metrics["sim_stats/lbm.collision/eps_max"] == 8.0


def test_nr_component_accumulator_update_and_summary():
    stats = MetricsAccumulator(SolverStepStats.kinds)
    stats.update(
        SolverStepStats(
            iter_mean=2.0,
            iter_p95=4.0,
            iter_max=5.0,
            converged_frac=0.9,
            hit_max_iter_frac=0.1,
            residual_max=1e-3,
            clamp_frac=0.05,
            fallback_frac=0.02,
            sample_count=100,
        )
    )
    stats.update(
        SolverStepStats(
            iter_mean=3.0,
            iter_p95=5.0,
            iter_max=6.0,
            converged_frac=0.8,
            hit_max_iter_frac=0.2,
            residual_max=1e-2,
            clamp_frac=0.10,
            fallback_frac=0.04,
            sample_count=120,
        )
    )
    out = stats.summary_scalars()
    assert out["steps"] == 2.0
    assert out["sample_count"] == 220.0
    assert out["iter_mean_avg"] == 2.5
    assert out["iter_p95_avg"] == 4.5
    assert out["iter_max"] == 6.0
    assert out["residual_max"] == 1e-2


def test_simulation_statistics_merge_rank_and_log_lines():
    stats_a = SimulationStatistics(log_every_n=2)
    stats_b = SimulationStatistics(log_every_n=2)
    step = SolverStepStats(
        iter_mean=1.0,
        iter_p95=2.0,
        iter_max=3.0,
        converged_frac=1.0,
        hit_max_iter_frac=0.0,
        residual_max=1e-6,
        clamp_frac=0.0,
        fallback_frac=0.0,
        sample_count=16,
    )
    stats_a.record("lbm.entropic", step)
    stats_b.record("lbm.entropic", step)
    stats_a.merge(stats_b)
    summary = stats_a.to_summary_dict()["lbm.entropic"]
    assert summary["steps"] == 2.0
    lines = stats_a.to_log_lines("lbm.entropic")
    assert lines[0] == "entropic"
    assert "iter_mean=" in " ".join(lines[1:])
    sum_lines = stats_a.format_summary_lines("lbm.entropic")
    assert sum_lines[0] == "summary entropic"
    assert "iter_mean_avg=" in " ".join(sum_lines[2:])


def test_a_window_is_the_steps_since_the_last_reset_and_the_run_is_all_of_them() -> (
    None
):
    """The cadence log reports the window's mean (its maxima are window maxima), not the
    step that happened to be logged; after a pull the window starts over and the run's
    totals do not."""
    stats = SimulationStatistics(log_every_n=2)
    key = "sim_stats/lbm.entropic/"
    for mean, peak in ((2.0, 9.0), (4.0, 3.0), (6.0, 1.0)):
        stats.record("lbm.entropic", SolverStepStats(iter_mean=mean, iter_max=peak))

    window = stats.to_tracker_metrics()
    assert window[key + "iter_mean"] == pytest.approx(4.0), "the mean, not the last 6"
    assert window[key + "iter_max"] == 9.0

    stats.reset_window()
    assert stats.logged_components() == [], "nothing since the pull"
    assert stats.to_tracker_metrics() == {}
    stats.record("lbm.entropic", SolverStepStats(iter_mean=10.0, iter_max=2.0))

    window = stats.to_tracker_metrics()
    assert window[key + "iter_mean"] == 10.0
    assert window[key + "iter_max"] == 2.0
    summary = stats.to_summary_dict()["lbm.entropic"]
    assert summary["steps"] == 4.0
    assert summary["iter_mean_avg"] == pytest.approx(5.5)
    assert summary["iter_max"] == 9.0


def test_a_scalar_component_has_a_window_and_a_run_too() -> None:
    stats = SimulationStatistics(log_every_n=2)
    for dt in (1.0, 3.0, 8.0):
        stats.record("finite_volume.step", FiniteVolumeStepMetrics(dt=dt, cfl=0.5))
    key = "sim_stats/finite_volume.step/dt"

    assert stats.to_tracker_metrics()[key] == pytest.approx(4.0)

    stats.reset_window()
    stats.record("finite_volume.step", FiniteVolumeStepMetrics(dt=2.0, cfl=0.5))

    assert stats.to_tracker_metrics()[key] == 2.0
    assert stats.to_summary_dict()["finite_volume.step"]["dt_avg"] == pytest.approx(3.5)
    assert stats.to_log_lines("finite_volume.step")[1].startswith("cfl=0.5000  dt=2")


def test_a_component_with_no_steps_in_its_window_reports_nothing() -> None:
    acc = MetricsAccumulator(SolverStepStats.kinds)
    assert acc.window_stats() == {}
    acc.update(SolverStepStats(iter_mean=2.0, sample_count=5))
    acc.update(SolverStepStats(iter_mean=4.0, sample_count=5))

    assert acc.window_stats()["iter_mean"] == pytest.approx(3.0)

    acc.reset_window()
    assert acc.window_stats() == {}
    assert acc.summary_scalars()["steps"] == 2.0


def test_the_numbers_of_several_ranks_reduce_to_the_runs() -> None:
    """Cell counts add, per-step means average over the ranks, maxima are the global
    maxima, and the steps are the ones every rank took: a rank's own `latest` is not the
    run's."""
    ranks = []
    for iter_mean, iter_max, residual in ((2.0, 5.0, 1e-6), (4.0, 3.0, 1e-4)):
        bag = SimulationStatistics(log_every_n=5)
        for _ in range(3):
            bag.record(
                "lbm.entropic",
                SolverStepStats(
                    iter_mean=iter_mean,
                    iter_p95=iter_max,
                    iter_max=iter_max,
                    residual_max=residual,
                    sample_count=10,
                ),
            )
        ranks.append(bag)

    reduced = SimulationStatistics.across_ranks(ranks)

    summary = reduced.to_summary_dict()["lbm.entropic"]
    assert summary["steps"] == 3.0
    assert summary["sample_count"] == 60.0
    assert summary["iter_mean_avg"] == pytest.approx(3.0)
    assert summary["iter_max"] == 5.0
    assert summary["residual_max"] == 1e-4
    assert reduced.log_every_n == 5
    window = reduced.to_tracker_metrics()
    assert window["sim_stats/lbm.entropic/iter_mean"] == pytest.approx(3.0)
    assert window["sim_stats/lbm.entropic/sample_count"] == 20.0, "cells per step"


def test_a_component_only_some_ranks_report_is_averaged_over_those_ranks() -> None:
    reporting = SimulationStatistics(log_every_n=5)
    reporting.record("finite_volume.step", FiniteVolumeStepMetrics(dt=2.0, cfl=0.5))
    silent = SimulationStatistics(log_every_n=5)

    summary = SimulationStatistics.across_ranks([reporting, silent]).to_summary_dict()

    assert summary["finite_volume.step"]["dt_avg"] == 2.0
    assert summary["finite_volume.step"]["cfl_max"] == 0.5


def pending(values: list[float], sample_count: int) -> PendingSample:
    return SolverStepStats.pending(
        torch.tensor(values, dtype=torch.float64), sample_count=sample_count
    )


def unreadable() -> PendingSample:
    """A sample whose numbers are on the ``meta`` device: reading them raises."""
    return SolverStepStats.pending(
        torch.zeros(8, device="meta", dtype=torch.float64), sample_count=1
    )


def test_a_sample_left_on_the_device_is_what_the_window_reports_once_read() -> None:
    """Recording one is not a device read; every reader of the statistics reads them
    first, and a pending sample is the same numbers a host-built one would be."""
    values = [2.0, 4.0, 5.0, 0.75, 1e-3, 0.05, 0.0, 0.25]
    now, later = SimulationStatistics(), SimulationStatistics()
    now.record(
        "lbm.levermore",
        SolverStepStats(
            iter_mean=2.0,
            iter_p95=4.0,
            iter_max=5.0,
            converged_frac=0.75,
            hit_max_iter_frac=0.25,
            residual_max=1e-3,
            clamp_frac=0.05,
            fallback_frac=0.0,
            sample_count=10,
        ),
    )
    later.record("lbm.levermore", pending(values, 10))
    assert later.to_summary_dict() == now.to_summary_dict()
    assert later.logged_components() == now.logged_components() == ["lbm.levermore"]
    assert later.to_log_lines("lbm.levermore") == now.to_log_lines("lbm.levermore")


def test_recording_a_pending_sample_reads_nothing_and_a_reader_does() -> None:
    stats = SimulationStatistics()
    stats.record("lbm.levermore", unreadable())
    with pytest.raises(NotImplementedError):
        stats.to_summary_dict()


def test_pending_samples_are_read_before_they_pile_up_and_before_a_reset() -> None:
    stats = SimulationStatistics()
    for _ in range(PENDING_LIMIT - 1):
        stats.record("lbm.levermore", unreadable())
    with pytest.raises(NotImplementedError):
        stats.record("lbm.levermore", unreadable())  # the limit: they are read

    stats = SimulationStatistics()
    for _ in range(3):
        stats.record("lbm.levermore", pending([1, 1, 1, 1, 0, 0, 0, 0], 1))
    stats.reset_window()  # the steps in the window it ends are not lost to the next
    assert stats.logged_components() == []
    assert stats.to_summary_dict()["lbm.levermore"]["steps"] == 3


def test_the_iteration_summary_stays_on_the_device_of_the_counts() -> None:
    steps = torch.tensor([1, 1, 2, 2, 3, 7, 1, 1, 2, 1])
    on_device = iter_stats_on_device(steps, max_steps=9)
    assert on_device.device == steps.device
    assert on_device.tolist() == [2.1, 7.0, 7.0]


@pytest.mark.parametrize("cells", [1, 2, 20, 21, 1000])
def test_the_p95_of_the_step_counts_is_the_kth_smallest_of_them(cells: int) -> None:
    """The discrete p95 of integer counts: the ``k``-th smallest, ``k`` the rank of the
    95th percentile."""
    generator = torch.Generator().manual_seed(cells)
    steps = torch.randint(0, 12, (cells,), generator=generator)
    mean, p95, peak = iter_stats_on_device(steps, max_steps=11).tolist()

    rank = max(1, min(cells, round(0.95 * (cells - 1)) + 1))
    assert p95 == float(steps.sort().values[rank - 1])
    assert mean == pytest.approx(float(steps.double().mean()))
    assert peak == float(steps.max())


def test_a_collisions_samples_and_a_solves_share_one_read_of_the_device() -> None:
    """Pending samples of different lengths (a Newton solve's eight numbers, a
    collision's four) are read together and each reaches its own component."""
    stats = SimulationStatistics()
    stats.record(
        "lbm.levermore", pending([2.0, 4.0, 5.0, 0.75, 1e-3, 0.05, 0.0, 0.25], 10)
    )
    stats.record(
        "lbm.collision",
        CollisionStepStats.pending(
            torch.tensor([0.01, 0.2, 0.5, 0.1], dtype=torch.float64)
        ),
    )
    stats.record(
        "lbm.levermore", pending([4.0, 6.0, 7.0, 0.5, 2e-3, 0.0, 0.0, 0.0], 10)
    )
    stats.record(
        "lbm.collision",
        CollisionStepStats.pending(
            torch.tensor([0.03, 0.4, 0.7, 0.3], dtype=torch.float64)
        ),
    )

    summary = stats.to_summary_dict()

    assert summary["lbm.levermore"]["iter_mean_avg"] == pytest.approx(3.0)
    assert summary["lbm.collision"]["eps_mean_avg"] == pytest.approx(0.02)
    assert summary["lbm.collision"]["eps_max_max"] == pytest.approx(0.4)
    assert summary["lbm.collision"]["active_frac_avg"] == pytest.approx(0.6)
    assert summary["lbm.collision"]["saturated_frac_max"] == pytest.approx(0.3)


def test_the_collision_window_reaches_the_trackers_and_the_console() -> None:
    stats = SimulationStatistics()
    stats.record(
        "lbm.collision",
        CollisionStepStats(eps_mean=0.01, eps_max=0.2, active_frac=0.5),
    )

    metrics = stats.to_tracker_metrics()
    lines = " ".join(stats.to_log_lines("lbm.collision"))

    assert metrics["sim_stats/lbm.collision/active_frac"] == 0.5
    assert metrics["sim_stats/lbm.collision/eps_max"] == 0.2
    assert "active_frac=50.00%" in lines and "eps_max=0.2000" in lines


def test_a_solve_with_no_step_reads_converged_and_nothing_else() -> None:
    summary = MetricsAccumulator(SolverStepStats.kinds).summary_scalars()

    assert summary["converged_frac_avg"] == 1.0
    assert {k: v for k, v in summary.items() if k != "converged_frac_avg"} == {
        "steps": 0.0,
        "sample_count": 0.0,
        "iter_max": 0.0,
        "residual_max": 0.0,
        "iter_mean_avg": 0.0,
        "iter_p95_avg": 0.0,
        "hit_max_iter_frac_avg": 0.0,
        "clamp_frac_avg": 0.0,
        "fallback_frac_avg": 0.0,
    }


def test_merging_keeps_the_larger_peak_whichever_side_it_was_on() -> None:
    low, high = (MetricsAccumulator(SolverStepStats.kinds) for _ in range(2))
    low.update(SolverStepStats(iter_max=3.0, residual_max=1e-3))
    high.update(SolverStepStats(iter_max=9.0, residual_max=1e-6))
    low.merge(high)
    high.merge(low)

    for acc in (low, high):
        summary = acc.summary_scalars()
        assert summary["iter_max"] == 9.0
        assert summary["residual_max"] == 1e-3


def test_ranks_that_took_different_numbers_of_steps_report_the_most() -> None:
    short, long = (MetricsAccumulator(SolverStepStats.kinds) for _ in range(2))
    short.update(SolverStepStats(iter_mean=2.0, sample_count=10))
    for _ in range(3):
        long.update(SolverStepStats(iter_mean=4.0, sample_count=10))

    summary = MetricsAccumulator.across_ranks([short, long]).summary_scalars()

    assert summary["steps"] == 3.0
    assert summary["sample_count"] == 40.0


def test_masked_iteration_statistics_equal_those_of_the_masked_cells_alone() -> None:
    steps = torch.tensor([[0, 3, 5, 1], [2, 2, 7, 0]], dtype=torch.int32)
    cells = torch.tensor([[True, False, True, True], [False, True, True, False]])

    assert torch.equal(
        iter_stats_on_device(steps, max_steps=8, cells=cells),
        iter_stats_on_device(steps[cells], max_steps=8),
    )


def test_masked_iteration_statistics_of_no_cell_are_zero() -> None:
    steps = torch.ones((2, 4), dtype=torch.int32)
    none = torch.zeros((2, 4), dtype=torch.bool)

    assert torch.equal(
        iter_stats_on_device(steps, max_steps=8, cells=none),
        torch.zeros(3, dtype=torch.float64),
    )
