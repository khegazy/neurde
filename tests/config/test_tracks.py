# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/config/tracks.py`: the schedules a runtime-control binding follows.

A track is a pure function of the clock, so its evaluators are pinned at their knots by
property (any ramp, any sine, any piecewise table); what a track does inside a running
solver -- logging its own completion once -- is read from a real rollout. A track the
group defines is found, validated, driven and fingerprinted through the
`testing/control_forcing_pulse` case.
"""

from __future__ import annotations

import inspect
import logging
import math

import pytest
from hypothesis import given
from neurde.config.components.runtime_control import RuntimeControlConfig, TrackConfig
from neurde.config.plain import to_plain_value
from neurde.config.tracks import (
    TrackValue,
    build_track,
    group_digests,
    kind_from_function,
    resolve_track_kinds,
    source_digest,
)
from neurde.context.identity import Identity, content_digest
from neurde.fields import Fields
from neurde.logging import NeurdeProcessLog
from neurde.runtime.control.actions import CONTROL_LOG_PREFIX
from neurde.runtime.control.engine import RuntimeControl
from tests.support import strategies as st_k
from tests.support.assertions import extra, log_messages
from tests.support.cases import compose_case
from tests.support.solvers import fresh_solver_for

PULSE = "testing/control_forcing_pulse"
PULSE_TRACK = "runtime_control.tracks.rate_pulse"

TOLERANCE = 1e-9


def _components(value: TrackValue) -> tuple[float, ...]:
    """A track's value as a tuple: a one-component track returns a bare float."""
    return value if isinstance(value, tuple) else (value,)


@pytest.mark.property
@given(spec=st_k.linear_track_specs())
def test_a_linear_track_is_y0_at_t0_and_y1_from_t1_on(
    spec: st_k.LinearTrackSpec,
) -> None:
    track = build_track(
        "ramp",
        TrackConfig.model_validate(
            {
                "type": "linear",
                "t0": spec.t0,
                "t1": spec.t1,
                "y0": list(spec.y0),
                "y1": list(spec.y1),
            }
        ),
    )
    assert _components(track.value(t=spec.t0 - 1.0, accepted_step=0)) == spec.y0
    assert _components(track.value(t=spec.t0, accepted_step=0)) == spec.y0
    assert _components(track.value(t=spec.t1, accepted_step=0)) == spec.y1
    assert _components(track.value(t=spec.t1 + 1.0, accepted_step=0)) == spec.y1


@pytest.mark.property
@given(spec=st_k.linear_track_specs())
def test_a_linear_track_is_the_mean_of_its_ends_at_the_midpoint(
    spec: st_k.LinearTrackSpec,
) -> None:
    track = build_track(
        "ramp",
        TrackConfig.model_validate(
            {
                "type": "linear",
                "t0": spec.t0,
                "t1": spec.t1,
                "y0": list(spec.y0),
                "y1": list(spec.y1),
            }
        ),
    )
    midpoint = _components(track.value(t=0.5 * (spec.t0 + spec.t1), accepted_step=0))
    assert midpoint == pytest.approx(
        [0.5 * (a + b) for a, b in zip(spec.y0, spec.y1, strict=True)],
        abs=TOLERANCE,
    )


@pytest.mark.property
@given(spec=st_k.sine_track_specs())
def test_a_sine_track_is_its_center_at_zero_phase_and_peaks_a_quarter_period_on(
    spec: st_k.SineTrackSpec,
) -> None:
    track = build_track(
        "osc",
        TrackConfig.model_validate(
            {
                "type": "sine",
                "amp": list(spec.amp),
                "omega": spec.omega,
                "center": list(spec.center),
                "phase": spec.phase,
            }
        ),
    )
    zero_phase = -spec.phase / spec.omega
    quarter_period = (math.pi / 2 - spec.phase) / spec.omega
    assert _components(track.value(t=zero_phase, accepted_step=0)) == pytest.approx(
        spec.center, abs=TOLERANCE
    )
    assert _components(track.value(t=quarter_period, accepted_step=0)) == (
        pytest.approx(
            [c + a for c, a in zip(spec.center, spec.amp, strict=True)],
            abs=TOLERANCE,
        )
    )


@pytest.mark.property
@given(knots=st_k.piecewise_track_knots())
def test_a_piecewise_track_passes_through_its_knots_and_holds_beyond_them(
    knots: tuple[tuple[float, float], ...],
) -> None:
    track = build_track(
        "table",
        TrackConfig.model_validate(
            {"type": "piecewise", "knots": [list(k) for k in knots]}
        ),
    )
    for x, y in knots:
        assert track.value(t=x, accepted_step=0) == pytest.approx(y, abs=TOLERANCE)
    assert track.value(t=knots[0][0] - 1.0, accepted_step=0) == knots[0][1]
    assert track.value(t=knots[-1][0] + 1.0, accepted_step=0) == knots[-1][1]


@pytest.mark.property
@given(knots=st_k.piecewise_track_knots())
def test_a_piecewise_track_is_the_mean_of_two_neighbouring_knots_between_them(
    knots: tuple[tuple[float, float], ...],
) -> None:
    track = build_track(
        "table",
        TrackConfig.model_validate(
            {"type": "piecewise", "knots": [list(k) for k in knots]}
        ),
    )
    for (x0, y0), (x1, y1) in zip(knots[:-1], knots[1:], strict=True):
        assert track.value(t=0.5 * (x0 + x1), accepted_step=0) == pytest.approx(
            0.5 * (y0 + y1), abs=TOLERANCE
        )


@pytest.mark.parametrize(
    ("time_base", "expected"),
    [
        pytest.param("physical_time", 3.0, id="physical_time_reads_t"),
        pytest.param("accepted_step", 7.0, id="accepted_step_reads_the_step"),
    ],
)
def test_the_time_base_picks_which_clock_a_track_reads(
    time_base: str, expected: float
) -> None:
    track = build_track(
        "ramp",
        TrackConfig.model_validate(
            {
                "type": "linear",
                "t0": 0.0,
                "t1": 10.0,
                "y0": 0.0,
                "y1": 10.0,
                "time": time_base,
            }
        ),
    )
    assert track.value(t=3.0, accepted_step=7) == pytest.approx(expected)


def test_a_linear_track_completion_is_logged_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    solver = fresh_solver_for(
        "testing/control_forcing_ramp", logger=NeurdeProcessLog("neurde.tests.control")
    )
    control = RuntimeControl.from_config(
        RuntimeControlConfig.model_validate(
            {
                "tracks": {
                    "cx": {
                        "type": "linear",
                        "t0": 0.0,
                        "t1": 2.0,
                        "y0": 0.0,
                        "y1": 1.0,
                        "time": "accepted_step",
                    }
                },
                "bindings": [{"target": "forcing.params.rate", "track": "cx"}],
            }
        )
    )
    assert control is not None

    with caplog.at_level(logging.INFO, logger="neurde.tests.control"):
        control.step(solver, t=0.0, accepted_step=1, dt=1.0, fields=Fields.ephemeral())
        caplog.clear()
        control.step(solver, t=0.0, accepted_step=2, dt=1.0, fields=Fields.ephemeral())
        assert any(
            CONTROL_LOG_PREFIX in m and "track cx completed" in m
            for m in log_messages(caplog)
        )

        caplog.clear()
        control.step(solver, t=0.0, accepted_step=3, dt=1.0, fields=Fields.ephemeral())
        assert not any("completed" in m for m in log_messages(caplog))


def test_a_linear_track_names_the_clock_at_which_it_stops_changing() -> None:
    ramp = build_track(
        "ramp",
        TrackConfig.model_validate(
            {"type": "linear", "t0": 0.0, "t1": 4.0, "y0": 0.0, "y1": 1.0}
        ),
    )
    wave = build_track(
        "wave", TrackConfig.model_validate({"type": "sinusoid", "omega": 0.5})
    )
    assert ramp.ends_at == 4.0
    assert wave.ends_at is None


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        pytest.param({"type": "nonesuch"}, "unknown track type", id="unknown_type"),
        pytest.param({"type": "sinusoid"}, "omega", id="missing_parameter"),
        pytest.param(
            {"type": "sinusoid", "omega": 1.0, "omga": 2.0}, "omga", id="misspelt"
        ),
        pytest.param({"type": "sinusoid", "omega": -1.0}, "omega", id="out_of_range"),
        pytest.param(
            {"type": "linear", "t0": 0, "t1": 1, "y0": [0.0, 1.0], "y1": 1.0},
            "differ in length",
            id="vector_mismatch",
        ),
        pytest.param({"type": "piecewise", "knots": []}, "knot", id="no_knots"),
        pytest.param(
            {"type": "sinusoid", "omega": 1.0, "time": "wall"}, "time", id="clock"
        ),
    ],
)
def test_a_track_is_refused_with_a_message_naming_what_is_wrong(
    spec: dict[str, object], expected: str
) -> None:
    with pytest.raises(ValueError, match=expected):
        build_track("t", TrackConfig.model_validate(spec))


def test_a_track_function_must_take_keyword_only_annotated_parameters() -> None:
    def positional(x: float, width: float) -> float:
        return x * width

    def unannotated(x: float, *, width) -> float:  # noqa: ANN001
        return x * width

    with pytest.raises(TypeError, match="keyword-only"):
        kind_from_function("p", positional, origin="group")
    with pytest.raises(TypeError, match="annotation"):
        kind_from_function("u", unannotated, origin="group")


def test_a_groups_track_function_is_found_by_its_name() -> None:
    run_cfg = compose_case(PULSE)
    kinds = resolve_track_kinds({"gaussian_pulse", "linear"}, run_cfg.simulation_name)
    assert kinds["gaussian_pulse"].origin == "group"
    assert kinds["linear"].origin == "library"


def test_an_unknown_track_type_is_refused_when_the_case_is_composed() -> None:
    with pytest.raises(ValueError, match="unknown track type"):
        compose_case(PULSE, (f"++{PULSE_TRACK}.type=nonesuch",))


def test_a_misspelt_parameter_of_a_groups_track_is_refused_when_composed() -> None:
    with pytest.raises(ValueError, match="heightt"):
        compose_case(PULSE, (f"++{PULSE_TRACK}.heightt=1.0",))


def test_a_groups_track_drives_the_forcing_law_as_its_function_says() -> None:
    run_cfg = compose_case(PULSE)
    assert run_cfg.runtime_control is not None
    track = run_cfg.runtime_control.tracks["rate_pulse"]
    peak, width, height = (extra(track, name) for name in ("peak", "width", "height"))
    solver = fresh_solver_for(PULSE)
    assert solver.runtime_control is not None

    recorded: list[float] = []
    steps = (0, 5, 10, 15)
    for step in steps:
        fields = Fields.ephemeral()
        solver.runtime_control.step(
            solver, t=0.0, accepted_step=step, dt=1.0, fields=fields
        )
        recorded.append(fields.forcing["rate"])

    assert recorded == pytest.approx(
        [height * math.exp(-0.5 * ((s - peak) / width) ** 2) for s in steps]
    )
    assert recorded[2] == max(recorded), "the pulse peaks at its `peak`"


def test_a_tracks_syntax_tree_ignores_comments_and_docstrings_but_not_arithmetic() -> (
    None
):
    base = "def f(x, *, a):\n    return a * x\n"
    commented = (
        "def f(x, *, a):\n"
        '    """Scale the clock."""\n'
        "    # a comment\n"
        "    return   a   *   x\n"
    )
    changed = "def f(x, *, a):\n    return a * x + 1.0\n"
    assert source_digest(commented) == source_digest(base)
    assert source_digest(changed) != source_digest(base)


def test_a_runs_identity_carries_the_fingerprint_of_its_groups_track() -> None:
    run_cfg = compose_case(PULSE)
    kind = resolve_track_kinds({"gaussian_pulse"}, run_cfg.simulation_name)[
        "gaussian_pulse"
    ]
    digest = source_digest(inspect.getsource(kind.function))

    assert group_digests(run_cfg.runtime_control, run_cfg.simulation_name) == {
        "gaussian_pulse": digest
    }
    assert Identity.from_run(run_cfg).control == content_digest(
        {
            **to_plain_value(run_cfg.runtime_control),
            "track_functions": {"gaussian_pulse": digest},
        }
    )


def test_a_library_only_control_block_hashes_without_any_function_fingerprint() -> None:
    run_cfg = compose_case("testing/control_forcing_ramp")
    assert group_digests(run_cfg.runtime_control, run_cfg.simulation_name) == {}
    assert Identity.from_run(run_cfg).control == content_digest(
        to_plain_value(run_cfg.runtime_control)
    )


def test_two_spellings_of_one_track_are_one_identity() -> None:
    """`t1=8` and `t1=8.0` are the same schedule, so they name the same dataset."""
    as_int = compose_case(
        "testing/control_inlet_ramp", ("runtime_control.tracks.inlet_ramp.t1=8",)
    )
    as_float = compose_case(
        "testing/control_inlet_ramp", ("runtime_control.tracks.inlet_ramp.t1=8.0",)
    )
    assert Identity.from_run(as_int).key == Identity.from_run(as_float).key
