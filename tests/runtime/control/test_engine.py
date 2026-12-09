# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/runtime/control/engine.py`: the control spine, stepped against real solvers.

Bindings are compiled at construction (and refused there when they name nothing real);
`RuntimeControl.step` then drives parameters, obstacle poses and the wall velocity a moving
obstacle gets, on the built solver of a ``motion/*`` or ``testing/*`` case.
"""

from __future__ import annotations

import pytest
import torch
from neurde.config.components.runtime_control import RuntimeControlConfig
from neurde.fields import Fields
from neurde.forcing.laws.linear import LinearForcingTerm
from neurde.obstacles.geometry import PosedObstacle
from neurde.runtime.control.engine import RuntimeControl
from neurde.simulation.access import kinetic_solver_of
from neurde.units.dimension import VELOCITY
from neurde.units.quantities import quantity_factor
from tests.support.lbm import forcing_law_of
from tests.support.solvers import fresh_solver_for

FORCING_RAMP = "testing/control_forcing_ramp"
RATE_RAMP = RuntimeControlConfig.model_validate(
    {
        "tracks": {
            "rate": {"type": "linear", "t0": 0.0, "t1": 2.0, "y0": 0.001, "y1": 0.005}
        },
        "bindings": [{"target": "forcing.params.rate", "track": "rate"}],
    }
)
"""A track that drives the forcing law's rate: 0.001 at t = 0 to 0.005 at t = 2."""


@pytest.mark.parametrize(
    ("binding", "spatial_ndim", "message"),
    [
        pytest.param(
            {"target": "experiments.custom_knob", "value": 1.0},
            3,
            "unsupported binding target",
            id="unknown_target",
        ),
        pytest.param(
            {"target": "parameters.mach", "value": 0.4},
            3,
            "unsupported binding target",
            id="a_physics_parameter",
        ),
        pytest.param(
            {"target": "obstacles.body.pose.center.0", "value": 1.0},
            3,
            "unknown component",
            id="numeric_pose_component",
        ),
        pytest.param(
            {"target": "obstacles.body.pose.center.z", "value": 1.0},
            2,
            "exceeds spatial dims",
            id="component_beyond_the_dimension",
        ),
    ],
)
def test_a_binding_that_names_nothing_real_is_refused_at_compile(
    binding: dict[str, object], spatial_ndim: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        RuntimeControl.from_config(
            RuntimeControlConfig.model_validate({"bindings": [binding]}),
            spatial_ndim=spatial_ndim,
        )


@pytest.mark.parametrize(
    "case",
    [
        pytest.param("ibm/cylinder_stationary", id="lattice"),
        pytest.param("ibm/cylinder_finite_volume", id="finite-volume"),
    ],
)
def test_a_pose_binding_moves_a_marker_obstacle_with_its_displacement_as_its_velocity(
    case: str,
) -> None:
    """A continuum-IBM obstacle is driven like a link wall: the center follows the track and
    its markers move with the displacement per step as their velocity."""
    solver = fresh_solver_for(case)
    immersed = kinetic_solver_of(solver).obstacles.immersed
    assert immersed is not None
    [obstacle] = immersed.obstacles
    assert (
        isinstance(obstacle.geometry, PosedObstacle) and obstacle.positions is not None
    )
    x, y = (float(c) for c in obstacle.geometry.center)
    markers = obstacle.positions.clone()
    # A track is authored in the case's length units, a cell is `cell` long in them.
    cell = solver.context.grid.case.dx
    speed = quantity_factor(
        VELOCITY,
        solver.context.units.conversion,
        solver.context.grid.D,
    )
    control = RuntimeControl.from_config(
        RuntimeControlConfig.model_validate(
            {
                "tracks": {
                    "path": {
                        "type": "linear",
                        "t0": 0.0,
                        "t1": 1.0,
                        "y0": [(x + 0.5) * cell, (y + 0.5) * cell],
                        "y1": [(x + 2.5) * cell, (y + 0.5) * cell],
                        "time": "accepted_step",
                    }
                },
                "bindings": [{"target": "obstacles.body.pose.center", "track": "path"}],
            }
        )
    )
    assert control is not None
    fields = Fields.ephemeral()

    control.step(solver, t=0.0, accepted_step=0, dt=1.0, fields=fields)
    control.step(solver, t=0.0, accepted_step=1, dt=1.0, fields=fields)

    assert float(obstacle.geometry.center[0]) == pytest.approx(x + 2.0)
    assert obstacle.wall_velocity is not None
    assert obstacle.wall_velocity.tolist() == pytest.approx([2.0 * cell / speed, 0.0])
    shift = torch.zeros_like(markers[0])
    shift[0] = 2.0
    torch.testing.assert_close(obstacle.positions - markers, shift.expand_as(markers))


def test_a_forcing_binding_drives_the_law() -> None:
    solver = fresh_solver_for(FORCING_RAMP)
    control = RuntimeControl.from_config(RATE_RAMP)
    assert control is not None

    control.step(solver, t=1.0, accepted_step=1, dt=1.0, fields=Fields.ephemeral())

    assert float(forcing_law_of(solver, LinearForcingTerm).rate) == pytest.approx(0.003)


def test_a_disabled_track_freezes_the_last_driven_value() -> None:
    solver = fresh_solver_for(FORCING_RAMP)
    control = RuntimeControl.from_config(
        RuntimeControlConfig.model_validate(
            {
                "tracks": {
                    "rate": {
                        "type": "linear",
                        "t0": 0.0,
                        "t1": 10.0,
                        "y0": 0.0,
                        "y1": 1.0,
                    }
                },
                "bindings": [{"target": "forcing.params.rate", "track": "rate"}],
            }
        )
    )
    assert control is not None
    law = forcing_law_of(solver, LinearForcingTerm)
    fields = Fields.ephemeral()

    control.step(solver, t=5.0, accepted_step=0, dt=1.0, fields=fields)
    assert float(law.rate) == pytest.approx(0.5)

    control.tracks["rate"].enabled = False
    control.step(solver, t=10.0, accepted_step=0, dt=1.0, fields=fields)
    assert float(law.rate) == pytest.approx(0.5)
