# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The nonequilibrium-entropy limiter
(`neurde.solver.lbm.collisions.entropic.numeric.entropy_limiter`): a cell at equilibrium
is left at the physical time, and a cell above the threshold is limited by its mode."""

from __future__ import annotations

import pytest
import torch
from neurde.fields import Fields
from neurde.solver.lbm.collisions.entropic.numeric.entropy_limiter import EntropyLimiter
from tests.support.lbm import lbm_solver
from tests.support.sensor_fields import TAU, N, carrier, field
from tests.support.solvers import fresh_solver_for, standalone_collision_for


def limiter_collision(block: str):
    """The model *block* configures on a box with open faces."""
    model = standalone_collision_for(
        "testing/minimal_compressible",
        "++case.collision=null",
        f"++case.collision={block}",
        task="simulate",
        grid=(N, N),
    )
    model.bind_periodic_axes(frozenset())
    return model


def applied_time_scale(fields: Fields) -> torch.Tensor:
    """The time the collision relaxes at: ``2 tau / scale``."""
    return 2.0 * fields.mesoscopic["time_scale"] / fields.mesoscopic["entropic_scale"]


def limiter(mode: str, **params: object):
    body = ", ".join(f"{key}: {value}" for key, value in params.items())
    return limiter_collision(
        f"{{type: entropic, method: entropy_limiter, mode: {mode}, input_dists: [F, Feq], {body}}}"
    )


def off_equilibrium(spike: float) -> Fields:
    """A carrier whose cell (4, 4) has ``F`` that far from ``Feq``, the rest at it."""
    fields = carrier(field(torch.ones(N, N)))
    departed = fields.dists["F"].clone()
    departed[0, 0, 4, 4] += spike
    fields.dists["F"] = departed
    return fields


@pytest.mark.parametrize("mode", ["trim", "homothety", "median", "smooth"])
def test_a_limiter_leaves_a_cell_at_equilibrium_at_the_physical_time(mode: str) -> None:
    fields = off_equilibrium(0.0)
    limiter(mode, threshold=1e-4)(fields)
    assert torch.allclose(
        applied_time_scale(fields),
        torch.full_like(fields.mesoscopic["time_scale"], TAU),
    )


def test_trim_equilibrates_a_cell_over_the_threshold_and_no_other() -> None:
    fields = off_equilibrium(0.05)
    limiter("trim", threshold=1e-3)(fields)
    time = applied_time_scale(fields)
    assert time[0, 0, 4, 4].item() == pytest.approx(1.0)
    others = torch.ones_like(time, dtype=torch.bool)
    others[0, 0, 4, 4] = False
    assert torch.allclose(time[others], torch.full_like(time[others], TAU))


def test_homothety_scales_the_departure_back_to_the_threshold() -> None:
    """After the limiter and the collision the cell's departure from equilibrium is
    ``(1 - 1/tau) sqrt(threshold / dS)`` of what it was: ``phi`` is that root."""
    threshold = 1e-3
    fields = off_equilibrium(0.05)
    model = limiter("homothety", threshold=threshold)
    model(fields)
    entropy = fields.mesoscopic["nonequilibrium_entropy"][0, 0, 4, 4].item()
    phi = (threshold / entropy) ** 0.5
    expected = 1.0 / (1.0 - phi * (1.0 - 1.0 / TAU))
    assert applied_time_scale(fields)[0, 0, 4, 4].item() == pytest.approx(expected)


def test_median_limits_a_lone_spike_but_not_a_cell_in_a_uniform_excursion() -> None:
    spike = off_equilibrium(0.05)
    limiter("median", threshold=1e-3)(spike)
    assert applied_time_scale(spike)[0, 0, 4, 4] > TAU

    everywhere = carrier(field(torch.ones(N, N)))
    everywhere.dists["F"] = everywhere.dists["F"] + 0.05
    limiter("median", threshold=1e-3)(everywhere)
    assert torch.allclose(
        applied_time_scale(everywhere),
        torch.full_like(everywhere.mesoscopic["time_scale"], TAU),
    )


def test_smooth_damps_more_the_further_a_cell_is_from_equilibrium() -> None:
    near, far = off_equilibrium(0.01), off_equilibrium(0.1)
    model = limiter("smooth", steepness=10.0)
    model(near)
    model(far)
    assert (
        applied_time_scale(far)[0, 0, 4, 4] > applied_time_scale(near)[0, 0, 4, 4] > TAU
    )


@pytest.mark.parametrize(
    ("overrides", "periodic"),
    [
        ((), (True, True)),
        (
            (
                "++case.boundary_conditions.Periodic.axes=[y]",
                "++case.boundary_conditions.x={low: {type: neuman}, high: {type: neuman}}",
            ),
            (False, True),
        ),
    ],
    ids=["periodic", "open_x"],
)
def test_the_limiter_is_told_which_axes_of_the_domain_wrap(
    overrides: tuple[str, ...], periodic: tuple[bool, ...]
) -> None:
    """A model that reads a cell's neighbours (the limiter's median) wraps or stops at
    the domain's faces as the case's boundary conditions say; the solver hands it
    that."""
    block = (
        "{type: entropic, method: entropy_limiter, mode: trim, input_dists: [F, Feq]}"
    )
    solver = lbm_solver(
        fresh_solver_for(
            "testing/minimal_compressible",
            "++case.collision=null",
            f"++case.collision={block}",
            *overrides,
        )
    )

    collision = solver.collision
    assert isinstance(collision, EntropyLimiter)
    assert collision.periodic == periodic
