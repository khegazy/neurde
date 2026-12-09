# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A finite-volume rollout stopped by a Slurm walltime preempt and resumed is the rollout that was
never stopped.

Every test is a real interrupted run (`interrupted_rollout`) and a real resume
(`resumed_rollout`) through the simulate driver, compared with the same run left alone.
What a resume has to put back is not only the carrier: the face map of the boundary (a
resume paints no initial condition, which is what stages it), the step the last accepted
trial took (the first trial reads it), what the force applicator and the time-stepping policy
carry, and the clock.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
from neurde.io.rollout.attrs import (
    LAST_COMPLETED_STEP_ATTR,
    ROLLOUT_STATUS_ATTR,
)
from tests.support.finite_volume_sl import reflective_walls
from tests.support.finite_volume_solver import sod_overrides
from tests.support.rollout_files import (
    interrupted_rollout,
    resumed_rollout,
    simulation_checkpoint_of,
    written_rollout,
)

STEPS = 400
"""The cap on accepted steps: far above what any case below takes to its end time."""
SERIES = (
    "observables/density",
    "observables/velocity",
    "observables/temperature",
    "observables/pressure",
    "time/time",
    "time/time_index",
)

type Case = tuple[str, tuple[str, ...]]

SLOW_RESUMES = frozenset(
    {
        (1, "an inlet past a blanked immersed cylinder"),
        (1, "a cylinder whose radius ramps with the accepted steps"),
        (3, "an inlet past a blanked immersed cylinder"),
        (3, "a forced periodic box around a no-slip adiabatic wall cylinder"),
        (3, "a forced periodic box around a no-slip isothermal wall cylinder"),
        (3, "a cylinder whose radius ramps with the accepted steps"),
    }
)
"""The ``(stop_at, case)`` resumes that take over 5 s."""

CASES: dict[str, Case] = {
    "open ends": ("sod/default", ("case.discretization.spatial.grid=[16]",)),
    "SI units with an inlet face": (
        "sod/default",
        sod_overrides("SI", inlet=True),
    ),
    "a constant force on a periodic box": (
        "testing/finite_volume_2d_uniform",
        (
            "case.discretization.spatial.grid=[8,8]",
            "case.discretization.spatial.length=[0.5,0.5]",
            "+case.physics.forcing_term={type: constant, force: [3.0, 0.0], "
            "force_centering: trapezoid_corrector}",
            "case.discretization.temporal.length=0.02",
        ),
    ),
    "an inlet past a blanked immersed cylinder": (
        "ibm/cylinder_finite_volume",
        (
            "case.discretization.spatial.grid=[40,24]",
            "case.discretization.spatial.length=[0.5,0.3]",
            "~case.obstacles.0.center",
            "+case.obstacles.0.center=[0.25,0.15]",
            "case.obstacles.0.radius=0.05",
            "case.discretization.temporal.length=0.005",
        ),
    ),
    **{
        f"a forced periodic box around a {kind} wall cylinder": (
            "testing/finite_volume_2d_uniform",
            (
                "case.discretization.spatial.grid=[16,16]",
                "case.discretization.spatial.length=[0.5,0.5]",
                "+case.physics.forcing_term={type: constant, force: [3.0, 0.0], "
                "force_centering: trapezoid_corrector}",
                "case.discretization.temporal.length=0.02",
                "++case.obstacles=[{kind: Cylinder, enforcement: link_wall, "
                "control_id: body, center: [0.25, 0.25], radius: 0.1, "
                f"wall: {wall}}}]",
            ),
        )
        for kind, wall in (
            ("no-slip adiabatic", "{type: solid_wall, reconstruction: grad}"),
            (
                "no-slip isothermal",
                "{type: solid_wall, reconstruction: grad, thermal: isothermal, "
                "wall_temperature: 1.2}",
            ),
            ("free-slip", "{type: solid_wall, momentum: free_slip}"),
        )
    },
    "a semi-Lagrangian periodic box": (
        "testing/finite_volume_sl_periodic",
        (
            "case.discretization.spatial.grid=[32]",
            "case.discretization.temporal.length=0.05",
        ),
    ),
    "a semi-Lagrangian box between two walls": (
        "testing/finite_volume_sl_periodic",
        (
            *reflective_walls(32, 0.5),
            "case.discretization.temporal.length=0.02",
        ),
    ),
    "a cylinder whose radius ramps with the accepted steps": (
        "ibm/cylinder_finite_volume",
        (
            "case.discretization.spatial.grid=[40,24]",
            "case.discretization.spatial.length=[0.5,0.3]",
            "~case.obstacles.0.center",
            "+case.obstacles.0.center=[0.25,0.15]",
            "case.obstacles.0.radius=0.05",
            "case.discretization.temporal.length=0.005",
            "++case.runtime_control.tracks.obstacle_radius={type: linear, "
            "time: accepted_step, t0: 0, t1: 30, y0: 0.05, y1: 0.065}",
            "++case.runtime_control.bindings=[{target: geometry.body.params.radius, "
            "track: obstacle_radius}]",
        ),
    ),
}


def _series(path: Path) -> dict[str, np.ndarray]:
    with h5py.File(path, "r") as f:
        return {name: f[name][...] for name in SERIES}


def _assert_same_run(resumed: dict[str, np.ndarray], straight: dict[str, np.ndarray]):
    assert resumed.keys() == straight.keys()
    for name, values in straight.items():
        assert resumed[name].shape == values.shape, name
        assert np.isfinite(resumed[name]).all(), name
        np.testing.assert_allclose(resumed[name], values, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize(
    ("stop_at", "name"),
    [
        pytest.param(stop_at, name, marks=pytest.mark.slow)
        if (stop_at, name) in SLOW_RESUMES
        else (stop_at, name)
        for stop_at in (1, 3)
        for name in CASES
    ],
)
def test_a_resumed_rollout_is_the_uninterrupted_one(
    tmp_path: Path, name: str, stop_at: int
) -> None:
    case, overrides = CASES[name]
    straight = _series(
        written_rollout(case, *overrides, tmp_path=tmp_path / "straight", steps=STEPS)
    )
    assert straight["time/time_index"].size > stop_at

    interrupted_rollout(
        case, *overrides, tmp_path=tmp_path / "jobs", stop_at=stop_at, steps=STEPS
    )
    resumed = _series(
        resumed_rollout(case, *overrides, tmp_path=tmp_path / "jobs", steps=STEPS)
    )

    _assert_same_run(resumed, straight)


@pytest.mark.parametrize(
    "name",
    [
        "a constant force on a periodic box",
        "a cylinder whose radius ramps with the accepted steps",
    ],
)
def test_a_chain_of_three_jobs_makes_one_gap_free_file(
    tmp_path: Path, name: str
) -> None:
    case, overrides = CASES[name]
    straight = _series(
        written_rollout(case, *overrides, tmp_path=tmp_path / "straight", steps=STEPS)
    )

    jobs = tmp_path / "jobs"
    interrupted_rollout(case, *overrides, tmp_path=jobs, stop_at=2, steps=STEPS)
    resumed_rollout(case, *overrides, tmp_path=jobs, steps=STEPS, stop_at=2)
    final = _series(resumed_rollout(case, *overrides, tmp_path=jobs, steps=STEPS))

    assert final["time/time_index"].tolist() == list(
        range(1, straight["time/time"].size + 1)
    )
    _assert_same_run(final, straight)


def test_the_file_says_how_far_each_job_got(tmp_path: Path) -> None:
    case, overrides = CASES["open ends"]
    straight = written_rollout(
        case, *overrides, tmp_path=tmp_path / "straight", steps=STEPS
    )
    with h5py.File(straight, "r") as f:
        total = int(f.attrs["accepted_steps"])

    path = interrupted_rollout(
        case, *overrides, tmp_path=tmp_path / "jobs", stop_at=3, steps=STEPS
    )
    with h5py.File(path, "r") as f:
        assert f.attrs[ROLLOUT_STATUS_ATTR] == "interrupted"
        assert int(f.attrs[LAST_COMPLETED_STEP_ATTR]) == 3
        assert f["time/time"].shape == (3,)

    finished = resumed_rollout(
        case, *overrides, tmp_path=tmp_path / "jobs", steps=STEPS
    )
    with h5py.File(finished, "r") as f:
        assert f.attrs[ROLLOUT_STATUS_ATTR] == "complete"
        assert int(f.attrs[LAST_COMPLETED_STEP_ATTR]) == total
        assert int(f.attrs["accepted_steps"]) == total
        assert int(f.attrs["time_slots_used"]) == total
        assert f["time/time"].shape == (total,)


def test_the_last_completed_step_of_a_resumed_job_counts_from_the_run_start(
    tmp_path: Path,
) -> None:
    """The step a file says it got to indexes the file, which holds the whole run."""
    case, overrides = CASES["open ends"]
    jobs = tmp_path / "jobs"
    interrupted_rollout(case, *overrides, tmp_path=jobs, stop_at=2, steps=STEPS)
    second = resumed_rollout(case, *overrides, tmp_path=jobs, steps=STEPS, stop_at=2)
    with h5py.File(second, "r") as f:
        assert int(f.attrs[LAST_COMPLETED_STEP_ATTR]) == 4

    finished = resumed_rollout(case, *overrides, tmp_path=jobs, steps=STEPS)
    with h5py.File(finished, "r") as f:
        total = int(f.attrs["accepted_steps"])
        assert int(f.attrs[LAST_COMPLETED_STEP_ATTR]) == total


def test_an_interrupted_rollout_leaves_a_checkpoint_a_finished_one_removes(
    tmp_path: Path,
) -> None:
    case, overrides = CASES["open ends"]
    path = interrupted_rollout(
        case, *overrides, tmp_path=tmp_path, stop_at=3, steps=STEPS
    )
    checkpoints = path.parents[2] / "sim_checkpoints"
    assert simulation_checkpoint_of(path).parent == checkpoints
    assert any(checkpoints.iterdir())

    resumed_rollout(case, *overrides, tmp_path=tmp_path, steps=STEPS)

    assert not any(checkpoints.iterdir())


def test_the_cap_on_accepted_steps_is_the_runs_and_not_each_jobs(
    tmp_path: Path,
) -> None:
    """A run preempted by its step cap ends at the cap whether or not it was resumed."""
    case, overrides = CASES["open ends"]
    cap = 8
    straight = _series(
        written_rollout(case, *overrides, tmp_path=tmp_path / "straight", steps=cap)
    )
    assert straight["time/time_index"].size == cap

    jobs = tmp_path / "jobs"
    interrupted_rollout(case, *overrides, tmp_path=jobs, stop_at=3, steps=cap)
    resumed = _series(resumed_rollout(case, *overrides, tmp_path=jobs, steps=cap))

    _assert_same_run(resumed, straight)


MOVING_WALL: Case = (
    "testing/finite_volume_2d_uniform",
    (
        "case.discretization.spatial.grid=[24,8]",
        "case.discretization.spatial.length=[0.75,0.25]",
        "case.discretization.temporal.length=0.12",
        "case.solver.transport.reconstruction.muscl=true",
        "++case.obstacles=[{kind: Box, enforcement: link_wall, control_id: piston, "
        "low: [0, 0], high: [0.09375, 0.21875], "
        "wall: {type: solid_wall, reconstruction: grad}}]",
        "~case.boundary_conditions",
        "++case.boundary_conditions={x: {low: {type: neuman}, high: "
        "{type: reflective}}, Periodic: {axes: [y]}}",
        "++case.runtime_control.tracks.face={type: linear, time: physical_time, "
        "t0: 0, t1: 0.12, y0: 0.09375, y1: 0.19375}",
        "++case.runtime_control.bindings=[{track: face, "
        "target: geometry.piston.params.high.x}]",
    ),
)
"""A wall box whose face moves three cells while the run lasts, into a gas between it and a
reflecting wall: the case states the box where it started."""


@pytest.mark.slow
@pytest.mark.parametrize("stop_at", [5, 20])
def test_a_resumed_rollout_of_a_moving_wall_is_the_uninterrupted_one(
    tmp_path: Path, stop_at: int
) -> None:
    """The wall is where the checkpoint had it (cells it had covered stay solid, cells
    the resume would hand over twice are not), and moves at the speed the track had."""
    case, overrides = MOVING_WALL
    straight = _series(
        written_rollout(case, *overrides, tmp_path=tmp_path / "straight", steps=STEPS)
    )
    assert straight["time/time_index"].size > stop_at

    interrupted_rollout(
        case, *overrides, tmp_path=tmp_path / "jobs", stop_at=stop_at, steps=STEPS
    )
    resumed = _series(
        resumed_rollout(case, *overrides, tmp_path=tmp_path / "jobs", steps=STEPS)
    )

    _assert_same_run(resumed, straight)
