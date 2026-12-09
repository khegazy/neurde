# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Cell maps (`neurde.simulation.cell_maps`): the policy that decides whether they are
stored, recorded and plotted, the window mean, and the components that produce them."""

from __future__ import annotations

import pytest
import torch
from neurde.config.components.io import IOConfig
from neurde.config.components.plots import PlotsConfig
from neurde.config.components.runtime_logging import RuntimeLoggingConfig
from neurde.fields import Fields
from neurde.simulation.cell_maps import (
    CellMapMeans,
    ResolvedCellMapsPolicy,
    cell_map_producers,
    resolve_cell_maps_policy,
)
from neurde.utils.tensor import ITER_COUNT_DTYPE
from tests.support.cases import compose_case
from tests.support.externals import RecordingTracker
from tests.support.rollout_files import simulate
from tests.support.solvers import fresh_solver_for

ENTROPIC = (
    "testing/minimal_weakly",
    "case.discretization.spatial.grid=[4,4]",
    "case.discretization.temporal.grid=4",
    "runtime_logging.every_n=2",
    "runtime_logging.store_cell_maps=true",
)


@pytest.mark.parametrize(
    ("store", "expected_off"),
    [(False, ("io.record_cell_maps", "plots.simulate.cell_maps")), (True, ())],
    ids=["master override off", "store on"],
)
def test_the_store_switch_governs_recording_and_plotting(
    store: bool, expected_off: tuple[str, ...]
) -> None:
    """``runtime_logging.store_cell_maps`` is the master switch: off, it disables the io
    and plot flags and names them; on, they stand and plotting follows the log
    cadence."""
    policy = resolve_cell_maps_policy(
        runtime_log_cfg=RuntimeLoggingConfig(every_n=50, store_cell_maps=store),
        io_cfg=IOConfig(record_cell_maps=True),
        plots_cfg=PlotsConfig.model_validate(
            {"simulate": {"cell_maps": {"enabled": True}}}
        ),
        suppress_rollout_logs=False,
    )

    assert policy.store is store
    assert policy.record is store
    assert policy.plot is store
    assert policy.disabled_by_override == expected_off
    if store:
        assert policy.plot_every_n == 50


def test_cell_map_means_window() -> None:
    """
    The window mean belongs to the rollout, not to a statistics bag.

    The run half accumulates once per accepted step from what the producers left on
    the carrier, so no component owns it -- and `take` starts the next window.
    """
    means_acc = CellMapMeans()
    a = torch.ones(1, 1, 2, 2, dtype=torch.float64)
    b = torch.full((1, 1, 2, 2), 3.0, dtype=torch.float64)
    means_acc.accumulate({"F_newton_iters": a})
    means_acc.accumulate({"F_newton_iters": b})
    means = means_acc.take()
    assert torch.allclose(
        means["F_newton_iters"],
        torch.full_like(means["F_newton_iters"], 2.0),
    )
    assert means_acc.take() == {}


def test_the_plot_cadence_is_the_policy_s() -> None:
    policy = ResolvedCellMapsPolicy(store=True, plot=True, plot_every_n=2)
    assert policy.should_plot_at(2) is True
    assert policy.should_plot_at(3) is False
    assert ResolvedCellMapsPolicy().should_plot_at(2) is False


@pytest.mark.parametrize(
    ("case", "keys"),
    [
        pytest.param("testing/minimal_weakly", ["entropic_nr_iters"], id="entropic"),
        pytest.param(
            "testing/minimal_compressible", ["G_newton_iters"], id="levermore"
        ),
        pytest.param("testing/minimal_swe", [], id="no iterative component"),
        pytest.param(
            "sod/default",
            ["limited_faces"],
            id="finite volume",
        ),
    ],
)
def test_the_iterative_components_of_a_run_are_the_producers_of_its_maps(
    case: str, keys: list[str]
) -> None:
    solver = fresh_solver_for(case)

    assert [p.cell_map_key for p in cell_map_producers(solver)] == keys


def test_a_producer_leaves_its_map_only_when_the_run_keeps_it() -> None:
    """A step either writes the ``uint8`` count or clears the slot, so a map from an
    earlier step is never read as this one's."""
    (producer,) = cell_map_producers(fresh_solver_for("testing/minimal_weakly"))
    fields = Fields.ephemeral()
    steps = torch.full((1, 1, 2, 2), 3, dtype=torch.int32)

    producer.store_cell_maps = True
    producer.publish_cell_map(fields, steps)
    assert fields.mesoscopic["entropic_nr_iters"].dtype == ITER_COUNT_DTYPE
    assert fields.mesoscopic["entropic_nr_iters"].eq(3).all()

    producer.store_cell_maps = False
    producer.publish_cell_map(fields, steps)
    assert "entropic_nr_iters" not in fields.mesoscopic


def test_the_faces_of_a_finite_volume_run_declare_their_map() -> None:
    solver = fresh_solver_for("sod/default", "runtime_logging.store_cell_maps=true")

    spec = solver.context.variables.catalog.get("limited_faces", "mesoscopic")

    assert spec is not None
    assert spec.owner == "RealizabilityLimiter"


@pytest.mark.parametrize(
    ("overrides", "declared", "recorded"),
    [
        pytest.param((), False, False, id="not kept"),
        pytest.param(("runtime_logging.store_cell_maps=true",), True, False, id="kept"),
        pytest.param(
            ("runtime_logging.store_cell_maps=true", "io.record_cell_maps=true"),
            True,
            True,
            id="recorded",
        ),
        pytest.param(
            ("io.record_cell_maps=true",), False, False, id="record without store"
        ),
    ],
)
def test_the_maps_a_run_keeps_are_declared_by_the_component_that_writes_them(
    overrides: tuple[str, ...], declared: bool, recorded: bool
) -> None:
    solver = fresh_solver_for("testing/minimal_weakly", *overrides)

    spec = solver.context.variables.catalog.get("entropic_nr_iters", "mesoscopic")

    assert (spec is not None) is declared
    if spec is not None:
        assert spec.owner == "EntropicNewtonRaphson"
        assert spec.record is recorded


# ---- a real rollout logs the heatmaps ----------------------------------------------


def _logged_figures(*plot_overrides: str) -> list[tuple[str, int | None]]:
    """The figures a four-step entropic rollout sends its tracker."""
    tracker = RecordingTracker()
    run_cfg = compose_case(ENTROPIC[0], [*ENTROPIC[1:], *plot_overrides])
    simulate(run_cfg, tracker=tracker)
    return tracker.figures


def test_a_rollout_logs_the_window_mean_heatmap_every_n_accepted_steps() -> None:
    figures = _logged_figures(
        "plots.simulate.cell_maps.enabled=true",
        "plots.simulate.cell_maps.log_tracker=true",
    )

    assert figures == [
        ("sim_stats/cell_maps/entropic_nr_iters", 2),
        ("sim_stats/cell_maps/entropic_nr_iters", 4),
    ]


def test_a_finite_volume_rollout_logs_the_map_of_its_limiter() -> None:
    tracker = RecordingTracker()
    run_cfg = compose_case(
        "sod/default",
        [
            "case.discretization.spatial.grid=[64]",
            "case.discretization.temporal.grid=4",
            "runtime_logging.every_n=2",
            "runtime_logging.store_cell_maps=true",
            "plots.simulate.cell_maps.enabled=true",
        ],
    )

    simulate(run_cfg, tracker=tracker)

    assert tracker.figures == [
        ("sim_stats/cell_maps/limited_faces", step) for step in (2, 4)
    ]


def test_a_levermore_rollout_logs_the_newton_map_of_its_population() -> None:
    tracker = RecordingTracker()
    run_cfg = compose_case(
        "testing/minimal_compressible",
        [
            "case.discretization.spatial.grid=[8,8]",
            "case.discretization.temporal.grid=4",
            "runtime_logging.every_n=2",
            "runtime_logging.store_cell_maps=true",
            "plots.simulate.cell_maps.enabled=true",
        ],
    )

    simulate(run_cfg, tracker=tracker)

    assert tracker.figures == [
        ("sim_stats/cell_maps/G_newton_iters", 2),
        ("sim_stats/cell_maps/G_newton_iters", 4),
    ]


@pytest.mark.parametrize("library", ["matplotlib", "plotly"])
def test_the_plots_backend_draws_the_logged_heatmap(library: str) -> None:
    tracker = RecordingTracker()
    run_cfg = compose_case(
        ENTROPIC[0],
        [
            *ENTROPIC[1:],
            "plots.simulate.cell_maps.enabled=true",
            f"plots.backend={library}",
        ],
    )

    simulate(run_cfg, tracker=tracker)

    assert tracker.figure_libraries == [library, library]


def test_the_tracker_prefix_names_the_logged_figure() -> None:
    figures = _logged_figures(
        "plots.simulate.cell_maps.enabled=true",
        "plots.simulate.cell_maps.tracker_prefix=run/maps",
    )

    assert {key for key, _ in figures} == {"run/maps/entropic_nr_iters"}
    assert len(figures) == 2


@pytest.mark.parametrize(
    "overrides",
    [
        ("plots.simulate.cell_maps.enabled=false",),
        (
            "plots.simulate.cell_maps.enabled=true",
            "plots.simulate.cell_maps.log_tracker=false",
        ),
        (
            "plots.simulate.cell_maps.enabled=true",
            "runtime_logging.store_cell_maps=false",
        ),
    ],
    ids=["disabled", "log_tracker off", "store off"],
)
def test_a_rollout_that_is_not_asked_to_plot_logs_no_figure(
    overrides: tuple[str, ...],
) -> None:
    assert _logged_figures(*overrides) == []
