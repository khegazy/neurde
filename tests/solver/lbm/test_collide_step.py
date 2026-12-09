# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The collide of an LBM step as a physics owns it: ``physics.collide(fields, step)``
with the solver's ``CollideStep`` (`neurde/solver/lbm/collide_step.py`)."""

from __future__ import annotations

import pytest
import torch
from neurde.fields import Fields
from neurde.fields.variables.names import viscous_time_key
from neurde.solver.lbm.collide_step import CollideStep
from neurde.solver.lbm.solver import LBMSolver
from neurde.units.relaxation import viscous_time_of
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.lbm import lbm_solver
from tests.support.solvers import fresh_solver_for

GAS = "testing/minimal_compressible"
"""``F`` and ``G`` on the entropic collision with a stabilizer."""
MHD = "testing/minimal_mhd"
"""``F`` and the vector ``Gmag`` on BGK."""


class RecordingStep(CollideStep):
    """The step of the solver, with the calls a physics makes to it written down."""

    def __init__(self, solver: LBMSolver, fields: Fields) -> None:
        super().__init__(solver, fields)
        self.calls: list[tuple[str, bool | None, bool | None]] = []
        self.times: dict[str, torch.Tensor] = {}

    def relax(
        self,
        label: str,
        viscous_time: torch.Tensor,
        *,
        stabilized: bool,
        own_time: bool = False,
    ) -> torch.Tensor:
        self.calls.append((label, stabilized, own_time))
        self.times[label] = viscous_time
        return super().relax(
            label, viscous_time, stabilized=stabilized, own_time=own_time
        )

    def deliver_sources(self) -> None:
        self.calls.append(("sources", None, None))
        super().deliver_sources()


def times_of(solver: LBMSolver, fields: Fields) -> dict[str, torch.Tensor]:
    """The viscous time of each population that the physics states for this step."""
    physics = solver.physics
    return physics.viscous_times(fields.observables, **physics.lattice_step())


def solver_and_start(case: str) -> tuple[LBMSolver, Fields]:
    """The solver of *case* and its initial state with the mass population pushed off
    its equilibrium, so that a stabilizer has something to act on."""
    solver = fresh_solver_for(case)
    solver = lbm_solver(solver)
    start = initial_fields(compose_case(case), solver)
    noise = torch.rand(
        start.dists["F"].shape,
        generator=torch.Generator().manual_seed(11),
        dtype=start.dists["F"].dtype,
    )
    start.dists["F"] = start.dists["F"] * (1.0 + 0.5 * noise)
    return solver, start


def test_the_compressible_collide_relaxes_f_then_g_with_the_scale_f_set_and_then_delivers() -> (
    None
):
    solver, start = solver_and_start(GAS)
    fields = start.clone()
    step = RecordingStep(solver, fields)

    with torch.no_grad():
        solver.physics.collide(fields, step)

    assert step.calls == [
        ("F", True, False),
        ("G", False, False),
        ("sources", None, None),
    ]
    step.require_complete()


def test_the_mhd_collide_relaxes_f_then_gmag_at_its_own_time_and_then_delivers() -> (
    None
):
    solver, start = solver_and_start(MHD)
    fields = start.clone()
    step = RecordingStep(solver, fields)

    with torch.no_grad():
        solver.physics.collide(fields, step)

    assert step.calls == [
        ("F", True, False),
        ("Gmag", False, True),
        ("sources", None, None),
    ]
    step.require_complete()


@pytest.mark.parametrize(
    "case",
    [
        "testing/minimal",
        "testing/minimal_compressible",
        "testing/minimal_compressible_mhd",
        "testing/minimal_mhd",
        "testing/minimal_swe",
        "testing/minimal_weakly",
    ],
)
def test_a_collide_flags_the_populations_whose_time_is_not_the_viscous_one(
    case: str,
) -> None:
    """
    A population with a time of its own (a magnetic field's resistivity) is flagged,
    which is what keeps a shock sensor off it.

    The flag agrees with the times the
    physics stated: that one is not the tensor of the mass population.
    """
    solver = lbm_solver(fresh_solver_for(case))
    start = initial_fields(compose_case(case), solver)
    physics = solver.physics
    mass = physics.populations.mass_label
    fields = start.clone()
    step = RecordingStep(solver, fields)

    with torch.no_grad():
        physics.collide(fields, step)

    own = {label: own_time for label, _, own_time in step.calls[:-1]}
    assert list(own) == list(physics.populations.labels)
    assert {label: step.times[label] is not step.times[mass] for label in own} == own
    step.require_complete()


def test_the_step_floors_a_viscous_time_below_its_validity_bound() -> None:
    """The floor is where the lattice reads the time: a physics that states a negative
    time still collides at ``tau = 1/2 + eps``."""
    solver, start = solver_and_start(GAS)
    step = CollideStep(solver, start.clone())
    time = torch.full_like(start.dists["F"][:, :1], -0.5)

    scale = step.time_scale("F", time)

    floor = 0.5 + solver.physics.numeric.eps
    assert bool((scale == floor).all())


def test_the_stabilizer_sets_the_scale_of_the_population_the_physics_says_so() -> None:
    """The mass population's by default, and a population that relaxes beside it reuses
    the scale on the carrier unless it is asked to be stabilized too."""
    solver, start = solver_and_start(GAS)
    times = times_of(solver, start)

    with torch.no_grad():
        reused = start.clone()
        step = CollideStep(solver, reused)
        step.relax("F", times["F"], stabilized=True)
        scale = reused.mesoscopic["stability_scale"]
        step.relax("G", times["G"], stabilized=False)
        assert reused.mesoscopic["stability_scale"] is scale

        recomputed = start.clone()
        step = CollideStep(solver, recomputed)
        step.relax("F", times["F"], stabilized=True)
        scale = recomputed.mesoscopic["stability_scale"]
        step.relax("G", times["G"], stabilized=True)
        assert recomputed.mesoscopic["stability_scale"] is not scale


def test_the_time_a_relax_returns_is_the_time_the_collision_applied() -> None:
    solver, start = solver_and_start(GAS)
    times = times_of(solver, start)
    fields = start.clone()
    step = CollideStep(solver, fields)

    with torch.no_grad():
        applied = step.relax("F", times["F"], stabilized=True)

    assert solver.collision is not None
    assert step.momentum_time_scale is applied
    assert fields.mesoscopic["momentum_time_scale"] is applied
    torch.testing.assert_close(applied, solver.collision.time_scale(fields))
    assert not torch.allclose(applied, fields.mesoscopic["time_scale"]), (
        "the stabilizer never intervened"
    )


def test_the_recorded_time_is_the_one_before_the_stabilizer_and_the_applied_one_is_2_tau_over_alpha() -> (
    None
):
    solver, start = solver_and_start(GAS)
    times = times_of(solver, start)
    fields = start.clone()
    step = CollideStep(solver, fields)

    with torch.no_grad():
        before = step.time_scale("F", times["F"])
        applied = step.relax("F", times["F"], stabilized=True)

    torch.testing.assert_close(fields.mesoscopic["time_scale"], before)
    torch.testing.assert_close(
        fields.mesoscopic[viscous_time_key("F")], viscous_time_of(before)
    )
    torch.testing.assert_close(
        applied, 2 * before / fields.mesoscopic["stability_scale"]
    )


def test_a_step_refuses_a_population_twice_and_one_the_physics_does_not_have() -> None:
    solver, start = solver_and_start(GAS)
    times = times_of(solver, start)
    step = CollideStep(solver, start.clone())

    with torch.no_grad():
        step.relax("F", times["F"], stabilized=True)
        with pytest.raises(ValueError, match="relaxed twice"):
            step.relax("F", times["F"], stabilized=True)
        with pytest.raises(ValueError, match="no population 'H'"):
            step.relax("H", times["F"], stabilized=False)


def test_a_collide_that_leaves_a_population_or_the_sources_out_is_refused() -> None:
    solver, start = solver_and_start(GAS)
    times = times_of(solver, start)

    with torch.no_grad():
        step = CollideStep(solver, start.clone())
        step.relax("F", times["F"], stabilized=True)
        step.deliver_sources()
        with pytest.raises(RuntimeError, match=r"did not relax \['G'\]"):
            step.require_complete()

        step = CollideStep(solver, start.clone())
        step.relax("F", times["F"], stabilized=True)
        step.relax("G", times["G"], stabilized=False)
        with pytest.raises(RuntimeError, match="did not deliver the step's sources"):
            step.require_complete()
        step.deliver_sources()
        step.require_complete()
        with pytest.raises(RuntimeError, match="delivered once"):
            step.deliver_sources()
