# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/runtime/control/resume.py`: what a checkpoint carries of the control spine.

The slice is collected from a real solver, written by a real interrupted rollout and put
back on a fresh solver. What a resume has to get right is the engine's own stateful
parts (hold counts, snapshots, the clock it last saw) and the driven parameters, in the
case's units whichever units the context is in when the checkpoint is written.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from neurde.checkpoints.simulation import load_simulation_checkpoint
from neurde.config.components.runtime_control import RuntimeControlConfig
from neurde.fields import Fields
from neurde.runtime.control.actions import ControlAction
from neurde.runtime.control.engine import RuntimeControl
from neurde.runtime.control.resume import RuntimeControlSnapshot, RuntimeResumeState
from neurde.solver.base import BaseSolver
from tests.support.assertions import extra, present
from tests.support.cases import UNIT_VARIANTS, compose_case
from tests.support.rollout_files import (
    interrupted_rollout,
    resumed_rollout,
    simulation_checkpoint_of,
    written_rollout,
)
from tests.support.solvers import fresh_solver_for

INLET_RAMP = "testing/control_inlet_ramp"
FORCING_RAMP = "testing/control_forcing_ramp"
FORCING_PULSE = "testing/control_forcing_pulse"
SOURCE_DRIVE = "testing/control_source_drive"
STEADY_STOP = "testing/control_steady_stop"
SMALL_GRID = "case.discretization.spatial.grid=[8,8]"

STEADY_HOLD = RuntimeControlConfig.model_validate(
    {
        "tracks": {
            "rate": {
                "type": "linear",
                "t0": 0.0,
                "t1": 10.0,
                "y0": 0.001,
                "y1": 0.009,
                "time": "accepted_step",
            }
        },
        "bindings": [{"target": "forcing.params.rate", "track": "rate"}],
        "alarms": {
            "flow_delta": {
                "type": "bulk",
                "quantity": "density",
                "reduce": "rel_l2_delta",
                "mask": "all",
            }
        },
        "signals": [
            {
                "id": "stop_when_steady",
                "when": {"alarm": "flow_delta", "op": "<=", "value": 1e-4, "hold": 4},
                "do": {"stop": "signal:flow_steady"},
            }
        ],
    }
)
"""A forcing-rate ramp and a steadiness signal that fires once a constant density has
held 4 checks."""


def _engine() -> RuntimeControl:
    control = RuntimeControl.from_config(STEADY_HOLD)
    assert control is not None
    return control


def _step(solver: BaseSolver, control: RuntimeControl, accepted_step: int) -> None:
    density = torch.ones(1, 1, 4, 4, dtype=torch.float64)
    control.step(
        solver,
        t=0.0,
        dt=1.0,
        accepted_step=accepted_step,
        fields=Fields.ephemeral(observables={"density": density}),
    )


def _step_until_stopped(
    solver: BaseSolver, control: RuntimeControl, first: int, last: int
) -> int | None:
    """The accepted step at which the solver's stop reason is set, or ``None``."""
    for accepted_step in range(first, last + 1):
        _step(solver, control, accepted_step)
        if solver.control_stop_reason is not None:
            return accepted_step
    return None


def _checkpoint_slice(rollout: Path) -> RuntimeResumeState:
    """The runtime-control slice of the newest simulation checkpoint of *rollout*."""
    payload = load_simulation_checkpoint(
        str(simulation_checkpoint_of(rollout)), torch.device("cpu")
    )
    state = RuntimeResumeState.from_checkpoint(payload["states"]["runtime"])
    assert state is not None
    return state


def test_the_slice_is_collected_from_the_host() -> None:
    solver = fresh_solver_for(INLET_RAMP, *UNIT_VARIANTS["lattice"])

    state = RuntimeResumeState.collect_from_solver(solver)

    assert state is not None
    assert state.obstacle_poses == {}


def test_a_run_with_obstacles_and_no_control_has_no_slice_because_nothing_moves_them() -> (
    None
):
    def build() -> BaseSolver:
        return fresh_solver_for(
            "testing/finite_volume_2d_uniform",
            "case.discretization.spatial.grid=[16,16]",
            "++case.obstacles=[{kind: Box, enforcement: link_wall, control_id: piston, "
            "low: [0.0, 0.0], high: [0.25, 0.9375], "
            "wall: {type: solid_wall, reconstruction: grad}}]",
        )

    solver = build()

    assert solver.runtime_control is None
    assert RuntimeResumeState.collect_from_solver(solver) is None
    assert present(solver.obstacles).poses() == (present(build().obstacles).poses())


def test_queued_actions_survive_a_checkpoint_round_trip() -> None:
    queued = [
        ControlAction(kind="set", target="forcing.params.rate", value=0.003),
        ControlAction(kind="start_track", track="mach"),
        ControlAction(kind="stop", reason="signal:steady"),
        ControlAction(kind="checkpoint", name="settled"),
    ]
    snapshot = RuntimeControlSnapshot(pending_actions=queued)

    restored = RuntimeControlSnapshot.from_checkpoint(snapshot.to_checkpoint())

    assert restored is not None
    assert restored.pending_actions == queued


def test_a_resumed_engine_fires_its_signal_on_the_step_an_unbroken_run_does() -> None:
    """
    The hold, the previous snapshot and the last clock all cross the checkpoint.

    A resume that dropped any of them would restart the hold and fire later than the run
    it continues; the straight run fixes the step it must fire on.
    """
    straight = _engine()
    straight_solver = fresh_solver_for(FORCING_RAMP)
    fired_straight = _step_until_stopped(straight_solver, straight, 1, 12)
    assert fired_straight == 5

    interrupted = _engine()
    interrupted_solver = fresh_solver_for(FORCING_RAMP)
    for accepted_step in range(1, 4):
        _step(interrupted_solver, interrupted, accepted_step)
    assert interrupted_solver.control_stop_reason is None
    snapshot = RuntimeControlSnapshot.from_checkpoint(
        RuntimeControlSnapshot.from_engine(interrupted).to_checkpoint()
    )
    assert snapshot is not None
    assert snapshot.signals[0].hold_count > 0

    resumed = _engine()
    snapshot.apply_to(resumed)
    resumed_solver = fresh_solver_for(FORCING_RAMP)
    assert _step_until_stopped(resumed_solver, resumed, 4, 12) == fired_straight

    restarted = _engine()
    fired_restarted = _step_until_stopped(
        fresh_solver_for(FORCING_RAMP), restarted, 4, 12
    )
    assert fired_restarted is not None
    assert fired_restarted > fired_straight


def test_an_interrupted_rollout_checkpoints_the_engines_state(tmp_path: Path) -> None:
    """The alarm's snapshot (taken every 5th step) and both signals are in the file."""
    rollout = interrupted_rollout(STEADY_STOP, tmp_path=tmp_path, stop_at=7, steps=40)

    control = _checkpoint_slice(rollout).runtime_control

    assert control is not None
    assert [signal.id for signal in control.signals] == [
        "stop_when_steady",
        "impossible_floor",
    ]
    assert list(control.alarm_snapshots) == ["flow_delta"]


def test_an_interrupted_checkpoint_records_the_driven_track_value(
    tmp_path: Path,
) -> None:
    stop_at = 2
    rollout = interrupted_rollout(
        INLET_RAMP, tmp_path=tmp_path, stop_at=stop_at, steps=6
    )
    ramp = compose_case(INLET_RAMP).runtime_control
    assert ramp is not None
    track = ramp.tracks["inlet_ramp"]
    assert extra(track, "t1") is not None and extra(track, "y1") is not None

    state = _checkpoint_slice(rollout)

    assert state.runtime_control is not None
    assert state.runtime_control.last_abs["boundary.x.low.velocity.x"] == pytest.approx(
        float(extra(track, "y1")) * stop_at / float(extra(track, "t1"))
    )


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(FORCING_RAMP, id="library_sine"),
        pytest.param(FORCING_PULSE, id="group_function"),
    ],
)
def test_a_driven_track_resumes_where_it_stopped(case: str, tmp_path: Path) -> None:
    """
    The recorded forcing rate of an interrupted-and-resumed run is the straight run's.

    The track is a pure function of the clock, so what the resume has to restore is the
    clock; a resume that restarted the track would repeat its first steps and diverge
    from the straight run's recorded drive here. A group's own function resumes the same
    way as a library one.
    """
    steps = 12
    straight = written_rollout(
        case, SMALL_GRID, tmp_path=tmp_path / "straight", steps=steps
    )
    interrupted_rollout(
        case, SMALL_GRID, tmp_path=tmp_path / "resumed", stop_at=5, steps=steps
    )
    resumed = resumed_rollout(
        case, SMALL_GRID, tmp_path=tmp_path / "resumed", steps=steps
    )

    with h5py.File(straight, "r") as expected, h5py.File(resumed, "r") as observed:
        straight_rate = np.asarray(expected["forcing/rate"])
        resumed_rate = np.asarray(observed["forcing/rate"])

    assert straight_rate.shape == (steps,)
    assert not np.allclose(straight_rate, straight_rate[0]), (
        "a constant drive proves nothing"
    )
    np.testing.assert_array_equal(resumed_rate, straight_rate)


def test_driven_sources_resume_where_they_stopped(tmp_path: Path) -> None:
    """A resumed run drives its sources from the clock it resumes at, so its recorded
    drive and the field it shaped are the straight run's: the law's driven values are
    not in the checkpoint, and the control applied at the start of the resumed rollout
    restores them."""
    steps = 14
    straight = written_rollout(
        SOURCE_DRIVE, tmp_path=tmp_path / "straight", steps=steps
    )
    interrupted_rollout(
        SOURCE_DRIVE, tmp_path=tmp_path / "resumed", stop_at=6, steps=steps
    )
    resumed = resumed_rollout(SOURCE_DRIVE, tmp_path=tmp_path / "resumed", steps=steps)

    with h5py.File(straight, "r") as expected, h5py.File(resumed, "r") as observed:
        for name in (
            "forcing/pulse_gain",
            "forcing/spinner_angle",
            "forcing/glider_position_x",
            "observables/density",
        ):
            reference = np.asarray(expected[name])
            assert reference.shape[-1:] != (0,)
            np.testing.assert_allclose(
                np.asarray(observed[name]),
                reference,
                rtol=1e-12,
                atol=1e-14,
                err_msg=name,
            )
        assert not np.allclose(
            np.asarray(expected["forcing/spinner_angle"]),
            np.asarray(expected["forcing/spinner_angle"])[0],
        ), "a constant drive proves nothing"
