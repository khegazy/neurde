# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The finite-volume time-stepping policy (`neurde/solver/finite_volume/timestepping/policy.py`): the
CFL step, the adapted CFL number a run carries across a checkpoint, which macroscopic
states a trial refuses, and what a refused or an accepted trial does.

The policy is built here from a `Kinetics`, a grid and the step's bookkeeping objects,
with no solver: that it can be is the point of it. The adapted CFL is state a resume
must restore: a rejected step halves it and an accepted one creeps it back toward what
the case asked for, so a resumed run that started again from `cfl_base` would re-take
the steps the original had learned not to take.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import pytest
import torch
from hypothesis import example, given
from neurde.config.components.solver import FiniteVolumeSolverConfig
from neurde.constants import (
    TRIAL_SINGULAR_DENSITY_OVERFLOW,
    TRIAL_SINGULAR_TEMP_OVERFLOW,
)
from neurde.context.numeric import Numeric
from neurde.fields import Fields
from neurde.kinetic.contracts import GradPopulationContract
from neurde.kinetic.gauge import FixedGauge
from neurde.solver.base.protocols import ComponentState, TimeSteppingPolicy
from neurde.solver.finite_volume.diagnostics import StabilizerDiagnostics
from neurde.solver.finite_volume.physics.compressible_fluids import (
    FiniteVolumeCompressibleFluids,
)
from neurde.solver.finite_volume.populations.kinetics import Kinetics
from neurde.solver.finite_volume.populations.population_map import PopulationLatticeMap
from neurde.solver.finite_volume.run_validation import AbortControls
from neurde.solver.finite_volume.step.work import FiniteVolumeStepWork
from neurde.solver.finite_volume.timestepping.policy import FiniteVolumeTimeStepping
from tests.support import strategies as st_k
from tests.support.assertions import RTOL
from tests.support.cases import compose_case
from tests.support.contexts import grid_context
from tests.support.fields import initial_fields
from tests.support.finite_volume_solver import (
    finite_volume_solver,
    invoke_step,
    single_cell_fields,
)
from tests.support.physics import lattice, physics_for
from tests.support.solvers import (
    build_finite_volume,
    fresh_solver_for,
    solver_for,
)
from torch import Tensor

if TYPE_CHECKING:
    from neurde.logging import NeurdeProcessLog

GAS = {
    "prandtl": 0.71,
    "specific_heat_ratio": 1.4,
    "dynamic_viscosity": 0.1,
    "R_specific": 1.0,
}
LABELS = ("ft", "gt")
RAW_SOD = "testing/finite_volume_raw_sod"
SMALL_SOD = "case.discretization.spatial.grid=[32]"


class _Logger:
    """A logger that keeps what it was told."""

    def __init__(self) -> None:
        self.warnings: list[str] = []
        self.infos: list[str] = []

    def warning(self, message: str, *args: object) -> None:
        self.warnings.append(message % args if args else message)

    def info(self, message: str, *args: object) -> None:
        self.infos.append(message % args if args else message)


class _Built:
    """A policy with the objects it was built from, which a test reads back."""

    def __init__(
        self,
        *,
        cfl: float = 0.2,
        cfl_min: float | None = None,
        min_dt: float | None = None,
        stall_cfl_ratio: float | None = None,
        stall_steps: int | None = None,
        dist_labels: tuple[str, ...] = LABELS,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        f_lattice = lattice("D2Q16")
        physics = physics_for(
            FiniteVolumeCompressibleFluids, GAS, velocity_set=f_lattice
        )
        # The precision the policy judges in (its roundoff and positivity guards);
        # the lattice stays float64, which the CFL step reads only through its nodes.
        self.numeric = Numeric(dtype=dtype, device=physics.numeric.device)
        self.kinetics = Kinetics(
            numeric=physics.numeric,
            physics=physics,
            lattice_map=PopulationLatticeMap.from_contracts(
                f_lattice,
                {
                    GradPopulationContract.F: f_lattice,
                    GradPopulationContract.G: f_lattice,
                },
            ),
            gauge=FixedGauge(f_lattice.reference_temperature),
            equilibria={},
        )
        self.lattice = f_lattice
        self.context = grid_context([16, 8], dx=0.125)
        self.work = FiniteVolumeStepWork()
        self.diagnostics = StabilizerDiagnostics()
        self.logger = _Logger()
        self.blanked: Tensor | None = None
        abort = AbortControls.for_dtype(
            dtype,
            FiniteVolumeSolverConfig(
                cfl=cfl,
                cfl_min=cfl_min,
                min_dt=min_dt,
                stall_cfl_ratio=stall_cfl_ratio,
                stall_steps=stall_steps,
            ),
        )
        self.policy = FiniteVolumeTimeStepping(
            self.numeric,
            self.kinetics,
            self.context,
            work=self.work,
            diagnostics=self.diagnostics,
            dist_labels=dist_labels,
            logger=cast("NeurdeProcessLog", self.logger),
            blanked_solid=lambda: self.blanked,
            cfl=cfl,
            cfl_min=abort.cfl_min,
            min_dt=abort.min_dt,
            stall_cfl_ratio=abort.stall_cfl_ratio,
            stall_steps=abort.stall_steps,
        )

    def cell(
        self,
        density: float = 1.0,
        temperature: float = 1.0,
        speed: float = 0.0,
        populations: tuple[float, float] | None = (1.0, 1.0),
        time: float = 0.0,
    ) -> Fields:
        fields = single_cell_fields(
            density,
            temperature,
            speed,
            dtype=self.numeric.dtype,
            populations=populations,
        )
        fields.observables["time"] = torch.tensor(time, dtype=self.numeric.dtype)
        return fields


def _uniform_observables(built: _Built, speed: float = 0.1) -> dict[str, Tensor]:
    dtype = built.numeric.dtype
    return {
        "velocity": torch.full((1, 2, 4, 4), speed, dtype=dtype),
        "temperature": torch.ones((1, 1, 4, 4), dtype=dtype),
    }


# --------------------------------------------------------------------------- #
# The CFL step
# --------------------------------------------------------------------------- #

ONE_D = (1, 2, 16)
TWO_D = (1, 2, 16, 8)


@pytest.mark.property
@pytest.mark.parametrize("shape", [ONE_D, TWO_D], ids=("1d", "2d"))
@given(data=st_k.seeds())
@example(data=0)
def test_the_cfl_step_is_the_smallest_axis_crossing_time(
    shape: tuple[int, ...], data: int
) -> None:
    """`compute_dt` (one batched `amax`) is the CFL number times the smallest over axes
    of spacing over the largest node speed of the lattice, whatever the velocity and
    the temperature of the cells: the per-axis loop is the stated formula."""
    built = _Built(cfl=0.37)
    built.policy.context = grid_context(list(shape[2:]), dx=0.125)
    grid = built.policy.context.grid
    generator = torch.Generator().manual_seed(data)
    u = 0.3 * (2.0 * torch.rand(shape, generator=generator, dtype=torch.float64) - 1.0)
    T = 1.0 + 0.1 * torch.rand(
        (1, 1, *shape[2:]), generator=generator, dtype=torch.float64
    )

    got = built.policy.compute_dt(observables={"velocity": u, "temperature": T})

    crossing = min(
        spacing / built.lattice.velocities[:, axis].abs().max().item()
        for axis, spacing in enumerate(grid.spacings)
    )
    assert got == pytest.approx(0.37 * crossing, rel=RTOL)


def test_the_cfl_step_scales_with_the_adapted_cfl_number() -> None:
    built = _Built(cfl=0.2)
    observables = _uniform_observables(built)
    full = built.policy.compute_dt(observables=observables)

    built.policy.cfl *= 0.5

    assert built.policy.compute_dt(observables=observables) == pytest.approx(0.5 * full)


def test_the_step_is_clipped_to_the_time_left() -> None:
    built = _Built()
    observables = _uniform_observables(built)
    policy = built.policy

    full = policy.compute_dt_for_step(observables=observables, max_dt=None)
    assert full > 0.0
    half = 0.5 * full
    assert policy.compute_dt_for_step(
        observables=observables, max_dt=half
    ) == pytest.approx(half)
    assert policy.compute_dt_for_step(observables=observables, max_dt=0.0) == 0.0
    assert policy.compute_dt_for_step(observables=observables, max_dt=-1.0) == 0.0
    assert (
        policy.compute_dt_for_step(observables=observables, max_dt=2.0 * full) == full
    )


@pytest.mark.parametrize(
    ("time_left", "expected"),
    [(0.25, 0.25), (-1.0, 0.0), (None, None)],
    ids=("clipped", "past-the-end", "step-bounded"),
)
def test_a_step_is_clipped_to_the_time_left_only_when_asked(
    time_left: float | None, expected: float | None
) -> None:
    built = _Built()
    built.policy.step_max_dt = 123.0

    built.policy.begin_step(time_left=time_left)

    assert built.policy.step_max_dt == expected


def test_a_trial_takes_the_clipped_cfl_step_and_hands_it_to_the_kernels() -> None:
    built = _Built()
    fields = built.cell(1.0, 1.0, 0.1)
    built.policy.begin_step(time_left=None)
    full = built.policy.compute_dt(observables=fields.observables)
    built.policy.begin_step(time_left=0.5 * full)

    built.policy.begin_trial(fields)

    assert built.policy.trial_dt == pytest.approx(0.5 * full)
    assert built.work.dt is not None
    assert built.work.dt.ndim == 0
    assert built.work.dt.dtype == built.numeric.dtype
    assert float(built.work.dt) == built.policy.trial_dt


def test_the_policy_is_the_solvers_time_stepping_policy_and_a_component_with_state() -> (
    None
):
    policy = _Built().policy
    step_policy: TimeSteppingPolicy = policy
    assert step_policy is policy
    assert isinstance(policy, ComponentState)


# --------------------------------------------------------------------------- #
# What the run carries across a checkpoint
# --------------------------------------------------------------------------- #


def test_an_unmoved_cfl_writes_no_section() -> None:
    """Most runs never reject, and an empty section would claim otherwise."""
    policy = _Built(cfl=0.3).policy
    assert policy.cfl == policy.cfl_base == 0.3
    assert policy.checkpoint_state() is None


def test_an_adapted_cfl_survives_a_round_trip() -> None:
    adapted = _Built(cfl=0.4).policy
    adapted.cfl = 0.25 * adapted.cfl_base
    payload = adapted.checkpoint_state()
    assert payload == {"cfl": 0.1}
    assert payload is not None

    resumed = _Built(cfl=0.4).policy
    resumed.load_checkpoint_state(payload)
    assert resumed.cfl == adapted.cfl
    assert resumed.cfl_base == 0.4


def test_a_fresh_run_starts_from_what_the_case_configured() -> None:
    policy = _Built(cfl=0.4).policy
    policy.cfl = 0.04
    policy.reset_state()
    assert policy.cfl == policy.cfl_base == 0.4


def test_a_rank_slice_leaves_the_cfl_alone() -> None:
    policy = _Built().policy
    policy.cfl = 0.07

    policy.localize_state(lambda tensor: tensor[..., :1])

    assert policy.cfl == 0.07


def test_the_solver_holds_the_policy_as_its_checkpointed_accept() -> None:
    """`stateful_components` is what the checkpoint's section names come from."""
    solver = solver_for(RAW_SOD)
    solver = finite_volume_solver(solver)
    assert isinstance(solver.step_policy, FiniteVolumeTimeStepping)
    assert solver.stateful_components()["step_policy"] is solver.step_policy
    assert solver.step_policy.cfl == solver.step_policy.cfl_base


def test_the_policy_holds_no_reference_to_the_solver() -> None:
    solver = finite_volume_solver(solver_for(RAW_SOD))
    held = vars(solver.step_policy).values()
    assert not any(value is solver for value in held)


def test_the_solvers_policy_shares_the_bookkeeping_it_was_built_from() -> None:
    """By reference, not by copy: what the step writes is what the policy reads."""
    solver = finite_volume_solver(solver_for(RAW_SOD))
    policy = solver.step_policy
    assert policy.context is solver.context
    assert policy.kinetics is solver.kinetics
    assert policy.work is solver.work
    assert policy.diagnostics is solver.diagnostics
    assert policy.dist_labels == solver.dist_labels


# --------------------------------------------------------------------------- #
# What a trial does with its verdict
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("cfl_fraction", "reaches_base"),
    [(0.5, False), (0.999, True), (1.5, True)],
    ids=("creeps-up", "stops-at-base", "above-base-untouched"),
)
def test_an_accepted_trial_relaxes_the_cfl_toward_base_without_overshoot(
    cfl_fraction: float, reaches_base: bool
) -> None:
    built = _Built(cfl=0.2)
    policy = built.policy
    base = policy.cfl_base
    policy.cfl = cfl_fraction * base
    fields = built.cell(1.0, 1.0, 0.1)
    backup = policy.begin_trial(fields)

    accepted, _ = policy.judge(backup, fields)

    assert accepted
    if cfl_fraction > 1.0:
        assert policy.cfl == cfl_fraction * base
    elif reaches_base:
        assert policy.cfl == base
    else:
        assert policy.cfl == pytest.approx(1.05 * cfl_fraction * base)


def test_an_accepted_trial_stamps_its_step_on_the_clock() -> None:
    built = _Built()
    fields = built.cell(1.0, 1.0, 0.1)
    backup = built.policy.begin_trial(fields)

    accepted, out = built.policy.judge(backup, fields)

    assert accepted
    assert out is fields
    assert fields.observables["dt"] == built.policy.trial_dt > 0.0


def test_a_refused_trial_halves_the_cfl_and_leaves_the_clock_alone() -> None:
    built = _Built(cfl=0.2)
    policy = built.policy
    fields = built.cell(1.0, 1.0, 0.1)
    backup = policy.begin_trial(fields)
    fields.observables["density"][...] = float("nan")

    accepted, out = policy.judge(backup, fields)

    assert not accepted
    assert out is fields
    assert policy.cfl == 0.1
    assert "dt" not in fields.observables


def test_a_trial_that_its_time_scheme_refused_is_refused_though_its_state_is_good() -> (
    None
):
    built = _Built(cfl=0.2)
    policy = built.policy
    fields = built.cell(1.0, 1.0, 0.1)
    backup = policy.begin_trial(fields)

    policy.refuse_trial("the stage solve did not converge")
    accepted, out = policy.judge(backup, fields)

    assert not accepted
    assert out is fields
    assert policy.cfl == 0.1
    assert "dt" not in fields.observables
    assert built.logger.infos == [
        "finite-volume trial refused by the time scheme: the stage solve did not converge"
    ]


def test_a_refusal_by_the_time_scheme_ends_with_the_trial_that_it_refused() -> None:
    built = _Built(cfl=0.2)
    policy = built.policy
    fields = built.cell(1.0, 1.0, 0.1)
    policy.refuse_trial("the stage solve did not converge")
    policy.judge(policy.begin_trial(fields), fields)

    accepted, _ = policy.judge(policy.begin_trial(fields), fields)

    assert accepted


def test_a_refused_trial_restores_the_state_it_started_from() -> None:
    built = _Built()
    policy = built.policy
    fields = built.cell(1.0, 1.0, 0.1, populations=(2.0, 3.0))
    before = fields.clone()
    backup = policy.begin_trial(fields)
    fields.observables["density"][...] = float("nan")
    fields.dists["ft"][...] = float("nan")
    fields.observables["temperature"][...] = -1.0

    policy.judge(backup, fields)

    for key in ("density", "velocity", "temperature"):
        assert torch.equal(fields.observables[key], before.observables[key])
    for key in LABELS:
        assert torch.equal(fields.dists[key], before.dists[key])


def test_a_refused_trial_restores_every_observable_it_started_from() -> None:
    """A physics that carries its pressure beside the temperature (``compressible_mhd``'s
    ``get_pressure`` reads the observable) would retry from the pressure of the candidate
    it refused: the retry fails at every CFL number, however small, and the halving
    never helps."""
    built = _Built()
    policy = built.policy
    fields = built.cell(1.0, 1.0, 0.1)
    fields.observables["pressure"] = torch.full_like(fields.observables["density"], 0.7)
    fields.observables["time"] = torch.tensor(0.25)
    backup = policy.begin_trial(fields)
    fields.observables["pressure"][...] = float("nan")
    fields.observables["temperature"][...] = -1.0
    fields.observables["time"] = torch.tensor(9.0)

    accepted, _ = policy.judge(backup, fields)

    assert not accepted
    assert torch.equal(
        fields.observables["pressure"],
        torch.full_like(fields.observables["density"], 0.7),
    )
    assert float(fields.observables["time"]) == 9.0


def test_a_refused_trial_records_the_cell_that_failed_at_the_step_that_failed() -> None:
    built = _Built(cfl=0.2)
    built.diagnostics.reset_for_run(telemetry_enabled=True)
    policy = built.policy
    fields = built.cell(1.0, 1.0, 0.1)
    backup = policy.begin_trial(fields)
    failed_dt = policy.trial_dt
    fields.observables["density"][...] = float("nan")

    policy.judge(backup, fields)

    failure = built.diagnostics.last_step_failure
    assert failure is not None
    assert failure.dt == failed_dt
    assert failure.cfl == 0.2


def test_a_state_every_trial_refuses_keeps_halving_the_cfl() -> None:
    built = _Built(cfl=0.2)
    policy = built.policy
    for refusals in range(1, 4):
        fields = built.cell(1.0, 1.0, 0.1)
        backup = policy.begin_trial(fields)
        fields.observables["velocity"][...] = float("inf")
        accepted, _ = policy.judge(backup, fields)
        assert not accepted
        assert policy.cfl == pytest.approx(0.2 * 0.5**refusals)


# --------------------------------------------------------------------------- #
# When a refusal ends the run
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("trial_dt", "cfl", "expected"),
    [
        (1e-3, 0.2, (False, None)),
        (1e-3, 1e-7, (False, None)),
        (1e-20, 0.2, (True, "solver_stopped:min_dt")),
        (1e-3, 1e-17, (True, "solver_stopped:cfl_min")),
    ],
    ids=("within-floors", "above-machine-epsilon", "step-below-clock", "cfl-below-eps"),
)
def test_a_refusal_aborts_the_run_only_past_a_floor(
    trial_dt: float, cfl: float, expected: tuple[bool, str | None]
) -> None:
    built = _Built()
    built.policy.clock = 1.0
    built.policy.first_dt = 1e-3
    built.policy.trial_dt = trial_dt
    built.policy.cfl = cfl

    assert built.policy.on_reject(consecutive_fails=1) == expected
    assert bool(built.logger.warnings) == expected[0]


@pytest.mark.parametrize(
    ("dtype", "eps"),
    [(torch.float64, 2.220446049250313e-16), (torch.float32, 1.1920928955078125e-07)],
    ids=("float64", "float32"),
)
def test_the_cfl_floor_is_the_machine_epsilon_of_the_run(
    dtype: torch.dtype, eps: float
) -> None:
    built = _Built(dtype=dtype)
    built.policy.trial_dt = 1.0

    assert built.policy.cfl_min == eps
    built.policy.cfl = 1.01 * eps
    assert built.policy.on_reject(consecutive_fails=1) == (False, None)
    built.policy.cfl = 0.99 * eps
    assert built.policy.on_reject(consecutive_fails=1) == (
        True,
        "solver_stopped:cfl_min",
    )


@pytest.mark.parametrize(
    ("dtype", "cfl", "halvings"),
    [
        (torch.float64, 0.2, 50),
        (torch.float64, 0.4, 51),
        (torch.float32, 0.2, 21),
    ],
    ids=("float64", "float64-double-cfl", "float32"),
)
def test_refusals_in_a_row_end_the_run_on_the_cfl_floor_after_the_derived_count(
    dtype: torch.dtype, cfl: float, halvings: int
) -> None:
    """Each refusal halves the CFL number, so it falls under ``eps`` after
    ``ceil(log2(cfl_base / eps))`` of them and no count of refusals in a row needs a
    limit of its own."""
    built = _Built(cfl=cfl, dtype=dtype)
    policy = built.policy
    assert halvings == math.ceil(math.log2(cfl / built.numeric.eps))

    refused = 0
    reason = None
    while reason is None:
        fields = built.cell(1.0, 1.0, 0.1)
        backup = policy.begin_trial(fields)
        fields.observables["density"][...] = float("nan")
        accepted, _ = policy.judge(backup, fields)
        assert not accepted
        refused += 1
        stop, reason = policy.on_reject(consecutive_fails=refused)
        assert stop == (reason is not None)
        assert refused <= halvings

    assert refused == halvings
    assert reason == "solver_stopped:cfl_min"


@pytest.mark.parametrize(
    ("clock", "first_dt", "trial_dt", "aborts"),
    [
        (1.0, 1e-3, 1e-15, False),
        (1.0, 1e-3, 1e-17, True),
        (0.0, 1e-3, 1e-15, False),
        (0.0, 1e-3, 1e-20, True),
        (1e-20, 1e-20, 1e-30, False),
        (1e6, 1e-3, 1e-11, True),
        (1e6, 1e-3, 1e-9, False),
    ],
    ids=(
        "step-resolves-the-clock",
        "step-lost-in-the-clock",
        "clock-at-zero-uses-the-first-step",
        "step-lost-against-the-first-step",
        "tiny-step-on-a-tiny-clock",
        "clock-sets-the-scale-late",
        "clock-sets-the-scale-late-resolved",
    ),
)
def test_a_refused_step_aborts_the_run_when_it_cannot_advance_the_clock(
    clock: float, first_dt: float, trial_dt: float, aborts: bool
) -> None:
    """``t + dt == t`` once ``dt < eps t``: the floor is ``eps max(t, first_dt)``, with
    no unit in it, so a tiny step on an equally tiny clock is fine."""
    built = _Built()
    built.policy.clock = clock
    built.policy.first_dt = first_dt
    built.policy.trial_dt = trial_dt

    expected = (True, "solver_stopped:min_dt") if aborts else (False, None)
    assert built.policy.on_reject(consecutive_fails=1) == expected
    if aborts:
        t = torch.tensor(clock, dtype=built.numeric.dtype)
        assert t + trial_dt == t or clock == 0.0


def test_the_clock_floor_follows_the_precision_of_the_run() -> None:
    """A step that moves a float64 clock does not move a float32 one."""
    for dtype, trial_dt, aborts in (
        (torch.float64, 1e-12, False),
        (torch.float32, 1e-12, True),
    ):
        built = _Built(dtype=dtype)
        built.policy.clock = 1.0
        built.policy.first_dt = 1e-3
        built.policy.trial_dt = trial_dt

        stop, reason = built.policy.on_reject(consecutive_fails=1)

        assert stop == aborts
        assert reason == ("solver_stopped:min_dt" if aborts else None)


def test_a_stated_absolute_step_floor_replaces_the_clock_floor() -> None:
    built = _Built(min_dt=1e-3)
    built.policy.clock = 1.0
    built.policy.first_dt = 1e-2
    built.policy.trial_dt = 1e-4

    assert built.policy.on_reject(consecutive_fails=1) == (
        True,
        "solver_stopped:min_dt",
    )
    built.policy.trial_dt = 2e-3
    assert built.policy.on_reject(consecutive_fails=1) == (False, None)


def test_a_trial_reads_the_clock_and_the_first_step_the_floor_is_judged_on() -> None:
    built = _Built()
    policy = built.policy

    policy.begin_trial(built.cell(1.0, 1.0, 0.1, time=0.25))
    first_step = policy.trial_dt
    assert policy.clock == 0.25
    assert policy.first_dt == first_step > 0.0

    policy.cfl *= 0.5
    policy.begin_trial(built.cell(1.0, 1.0, 0.1, time=0.5))
    assert policy.clock == 0.5
    assert policy.trial_dt < first_step
    assert policy.first_dt == first_step

    policy.reset_state()
    assert policy.first_dt == 0.0


def test_the_abort_reason_names_the_failed_step_and_the_cfl() -> None:
    built = _Built()
    built.policy.trial_dt = 2e-3
    built.policy.cfl = 3e-17

    built.policy.on_reject(consecutive_fails=1)

    assert built.logger.warnings == [
        "finite-volume rollout abort: solver_stopped:cfl_min "
        "(consecutive_fails=1 dt=2.000e-03 cfl=3.000e-17)"
    ]


def _crawl(
    built: _Built, *, cfl_that_passes: float, trials: int
) -> tuple[int, str | None]:
    """Drive the policy against a state that refuses every CFL number above one: the
    accepted steps taken, and why the run stopped (``None`` if it did not)."""
    policy = built.policy
    taken = 0
    for _ in range(trials):
        fields = built.cell(1.0, 1.0, 0.1)
        backup = policy.begin_trial(fields)
        if policy.cfl > cfl_that_passes:
            fields.observables["density"][...] = float("nan")
        accepted, _ = policy.judge(backup, fields)
        taken += int(accepted)
        if not accepted:
            stop, reason = policy.on_reject(consecutive_fails=1)
            if stop:
                return taken, reason
    return taken, None


def test_a_state_that_refuses_every_larger_step_stalls_the_run_instead_of_crawling() -> (
    None
):
    """
    The CFL number creeps back 5 % an accepted step and halves at a refusal, so a state
    that fails above some CFL number holds it at that limit (about one refusal in 15):

    ``cfl_min`` is never reached and the run takes its whole step budget at a hundred
    thousandth of the step the case asked for.
    """
    limit = 1e-5
    guarded = _Built(cfl=0.2, stall_steps=500)
    steps, reason = _crawl(guarded, cfl_that_passes=limit, trials=20000)
    assert reason == "solver_stopped:cfl_stalled"
    assert steps < 1500
    assert guarded.policy.cfl < 1e-3 * guarded.policy.cfl_base

    unguarded = _Built(cfl=0.2, stall_steps=10**9)
    assert _crawl(unguarded, cfl_that_passes=limit, trials=20000)[1] is None


def test_a_step_at_a_sizeable_cfl_number_ends_the_count_of_stalled_steps() -> None:
    built = _Built(cfl=0.2, stall_cfl_ratio=0.1)
    policy = built.policy
    for cfl, expected in ((0.01, 1), (0.01, 2), (0.15, 0), (0.01, 1)):
        policy.cfl = cfl
        fields = built.cell(1.0, 1.0, 0.1)
        backup = policy.begin_trial(fields)
        assert policy.judge(backup, fields)[0]
        assert policy.stalled_steps == expected


@pytest.mark.parametrize(
    ("stalled", "expected"),
    [
        (999, (False, None)),
        (1000, (True, "solver_stopped:cfl_stalled")),
    ],
    ids=("short-of-the-count", "at-the-count"),
)
def test_a_refusal_aborts_a_stalled_run_only_once_it_has_counted_enough(
    stalled: int, expected: tuple[bool, str | None]
) -> None:
    built = _Built(stall_steps=1000)
    built.policy.trial_dt = 1e-3
    built.policy.stalled_steps = stalled

    assert built.policy.on_reject(consecutive_fails=1) == expected


def test_a_fresh_run_starts_its_stall_count_again() -> None:
    built = _Built()
    built.policy.stalled_steps = 7

    built.policy.reset_state()

    assert built.policy.stalled_steps == 0


# --------------------------------------------------------------------------- #
# Which states are refused
# --------------------------------------------------------------------------- #


def test_the_case_initial_condition_is_acceptable() -> None:
    solver = fresh_solver_for("sod/default", SMALL_SOD)
    run_cfg = compose_case("sod/default", [SMALL_SOD])
    fields = initial_fields(run_cfg, solver)
    policy = finite_volume_solver(solver).step_policy
    assert policy.candidate_is_acceptable(fields)
    assert not policy.bad_state_mask(fields).any()


@pytest.mark.parametrize(
    ("density", "temperature", "speed"),
    [
        (0.0, 1.0, 0.0),
        (float("inf"), 1.0, 0.0),
        (1.0, 1.0, float("nan")),
        (1.0, -1.0, 0.0),
    ],
    ids=("zero-density", "infinite-density", "nan-velocity", "negative-temperature"),
)
def test_a_non_physical_macroscopic_state_is_bad(
    density: float, temperature: float, speed: float
) -> None:
    built = _Built()
    mask = built.policy.bad_state_mask(built.cell(density, temperature, speed))
    assert mask.any()
    assert not built.policy.candidate_is_acceptable(
        built.cell(density, temperature, speed)
    )


def test_a_unit_gas_at_rest_is_not_bad() -> None:
    built = _Built()
    fields = built.cell(1.0, 1.0, 0.0)
    assert not built.policy.bad_state_mask(fields).any()
    assert built.policy.candidate_is_acceptable(fields)


@pytest.mark.parametrize(
    ("density", "temperature", "speed", "expected"),
    [
        (1.0e-6, None, 0.0, True),
        (1.0, None, 2.0, True),
        (1.0e-6, 1.0e-200, 2.0, False),
        (TRIAL_SINGULAR_DENSITY_OVERFLOW * 10.0, 0.1, 0.0, True),
        (1.0, TRIAL_SINGULAR_TEMP_OVERFLOW * 10.0, 0.0, True),
    ],
    ids=(
        "near-vacuum-at-floor-temperature",
        "mass-at-floor-temperature",
        "near-vacuum-just-above-the-floor",
        "density-overflow",
        "temperature-overflow",
    ),
)
def test_a_singular_frame_is_bad(
    density: float, temperature: float | None, speed: float, expected: bool
) -> None:
    """A temperature on the floor (the clamp of a negative internal energy) at any
    density or speed, or overflow-scale observables, cannot feed Grad; a near vacuum whose
    temperature is small but above the floor is a frame."""
    built = _Built()
    floor = float(built.numeric.floor)
    fields = built.cell(density, floor if temperature is None else temperature, speed)
    assert bool(built.policy.bad_state_mask(fields).any()) == expected


@pytest.mark.parametrize(
    ("density", "internal_energy_factor", "expected"),
    [
        (0.65, 1.0, True),
        (0.1, 1.0, True),
        (2.0, 1.0, True),
        (0.65, 1.0e6, False),
    ],
    ids=("low-density", "near-vacuum", "dense", "energy-above-the-floor"),
)
def test_a_cell_with_no_internal_energy_left_is_bad_at_any_density(
    density: float, internal_energy_factor: float, expected: bool
) -> None:
    """
    A physics that carries its internal energy floors that, so the temperature of a.

    cell with none left is ``(gamma - 1) floor / rho``: above its own floor wherever the
    density is under ``gamma - 1``, where the temperature test alone accepted it (a
    shock bench ran to its end with a cell at the floor).
    """
    built = _Built()
    floor = float(built.numeric.floor)
    gamma_minus_one = 2.0 / 3.0
    energy = floor * internal_energy_factor
    fields = built.cell(density, gamma_minus_one * energy / density, 0.1)
    fields.observables["internal_energy"] = torch.full_like(
        fields.observables["density"], energy
    )

    assert bool(built.policy.bad_state_mask(fields).any()) == expected


def test_a_speed_past_the_overflow_scale_is_bad() -> None:
    built = _Built()
    fields = built.cell(1.0, 1.0, 1.0e300)
    assert built.policy.bad_state_mask(fields).any()


def test_a_negative_population_does_not_make_a_state_bad() -> None:
    """The finite-volume update takes negative populations: only non-finite ones are bad."""
    built = _Built()
    fields = built.cell(1.0, 1.0, 0.0, populations=(-1.0, float(built.numeric.floor)))
    assert not built.policy.bad_state_mask(fields).any()


def test_a_non_finite_population_makes_a_state_bad() -> None:
    built = _Built()
    fields = built.cell(1.0, 1.0, 0.0, populations=(float("nan"), 1.0))
    assert built.policy.bad_state_mask(fields).any()


def test_only_the_labelled_populations_are_checked() -> None:
    built = _Built(dist_labels=("gt",))
    fields = built.cell(1.0, 1.0, 0.0, populations=(float("nan"), 1.0))
    assert not built.policy.bad_state_mask(fields).any()


def _row(built: _Built, bad_cell: int, cells: int = 4) -> Fields:
    """A row of unit gas with one cell's density set to NaN."""
    dtype = built.numeric.dtype
    density = torch.ones((1, 1, cells), dtype=dtype)
    density[..., bad_cell] = float("nan")
    return Fields.build(
        catalog=None,
        dists={},
        observables={
            "density": density,
            "temperature": torch.ones((1, 1, cells), dtype=dtype),
            "velocity": torch.zeros((1, 2, cells), dtype=dtype),
        },
    )


def test_a_blanked_solid_cell_is_a_reservoir_not_a_bad_state() -> None:
    built = _Built()
    solid = torch.zeros(4, dtype=torch.bool)
    solid[1] = True
    built.blanked = solid

    mask = built.policy.bad_state_mask(_row(built, bad_cell=1))
    assert not mask.any()
    assert built.policy.candidate_is_acceptable(_row(built, bad_cell=1))

    other = built.policy.bad_state_mask(_row(built, bad_cell=2))
    assert other.flatten().tolist() == [False, False, True, False]


def test_with_no_obstacles_every_cell_counts() -> None:
    built = _Built()
    assert built.blanked is None
    mask = built.policy.bad_state_mask(_row(built, bad_cell=1))
    assert mask.flatten().tolist() == [False, True, False, False]


def test_a_blanked_mask_of_another_shape_is_not_applied() -> None:
    """A face probe's carrier has a different spatial shape than the cell mask."""
    built = _Built()
    built.blanked = torch.ones(7, dtype=torch.bool)

    assert built.policy.bad_state_mask(_row(built, bad_cell=1)).any()


# --------------------------------------------------------------------------- #
# The policy in a run
# --------------------------------------------------------------------------- #


def _refuse_first(policy: FiniteVolumeTimeStepping) -> Callable[[Fields], bool]:
    judge = policy.candidate_is_acceptable
    judged: list[bool] = []

    def refuse_the_first(candidate: Fields) -> bool:
        judged.append(True)
        return len(judged) > 1 and judge(candidate)

    return refuse_the_first


def test_a_refused_trial_in_a_run_hands_back_the_state_it_started_from(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The candidate of a refused trial is discarded: collide, advect and the face pass
    have written to the carrier and to the step's work, and none of it survives."""
    run_cfg = compose_case("sod/default", [SMALL_SOD])
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    fields = initial_fields(run_cfg, solver)
    monkeypatch.setattr(
        solver.step_policy,
        "candidate_is_acceptable",
        _refuse_first(solver.step_policy),
    )
    start = fields.clone()

    out, accepted = invoke_step(solver, fields)
    assert not accepted
    assert out is not None
    for key in ("density", "velocity", "temperature"):
        assert torch.equal(out.observables[key], start.observables[key])
    for key in solver.dist_labels:
        assert torch.equal(out.dists[key], start.dists[key])
    assert solver.step_policy.cfl == 0.5 * solver.step_policy.cfl_base
    assert solver.work.scratch is None or not solver.work.scratch.has_advected

    out, accepted = invoke_step(solver, out)
    assert accepted
    assert solver.step_policy.cfl == pytest.approx(
        0.5 * 1.05 * solver.step_policy.cfl_base
    )
