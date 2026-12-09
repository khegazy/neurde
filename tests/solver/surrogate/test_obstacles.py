# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The obstacles of a surrogate (`neurde/solver/surrogate/obstacles.py`): the mask that a
network reads, and the runtime control that moves the obstacles it was built from."""

from __future__ import annotations

import pytest
import torch
from neurde.fields import Fields
from neurde.normalization import SOLVER_UNITS
from neurde.solver.surrogate.network import NetworkSurrogate
from neurde.solver.surrogate.obstacles import FLUID_MASK
from tests.support.assertions import narrow, present
from tests.support.cases import compose_case
from tests.support.solvers import surrogate_for

CASE = "testing/minimal_compressible"
GRID = 48
"""The cells along each axis of ``CASE``."""
CYLINDER = (
    "++case.obstacles=[{kind: Cylinder, enforcement: link_wall, control_id: body, "
    "center: {cell: [8, 8]}, radius: 3, wall: {type: solid_wall}}]"
)
SLIDE = (
    "++case.runtime_control.tracks.x={type: linear, time: accepted_step, t0: 0, "
    "t1: 4, y0: 8.5, y1: 12.5}",
    "++case.runtime_control.bindings=[{track: x, target: obstacles.body.pose.center.x},"
    " {track: x, target: forcing.params.gain}]",
)
OBSERVABLES = ("++surrogate.observables=[density,velocity]", "++surrogate.dists=[]")


class _Probe(torch.nn.Module):
    """A stand-in network that records what it is given."""

    def __init__(self, out_channels: int) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.seen: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen = x
        return torch.zeros_like(x[:, : self.out_channels])


def _surrogate(*overrides: str, model: str = "fno") -> NetworkSurrogate:
    solver = surrogate_for(
        CASE,
        *(
            ()
            if model == "kinetic_transformer"
            else ("++surrogate.use_periodic_bc=false",)
        ),
        *OBSERVABLES,
        "++surrogate.obstacles=[fluid_mask]",
        *overrides,
        model=model,
    )
    return narrow(solver, NetworkSurrogate)


def _carrier(solver: NetworkSurrogate) -> Fields:
    """A carrier at rest on the grid of *solver*, with no obstacle field stated."""
    numeric = solver.numeric
    return solver.make_fields(
        observables={
            "density": numeric.ones((1, 1, GRID, GRID)),
            "velocity": numeric.zeros((1, 2, GRID, GRID)),
            "time_index": 0,
            "dt": 1.0,
            "time": numeric.tensor(0.0),
        }
    )


def _solid_centre(mask: torch.Tensor) -> list[float]:
    """The centre of the cells that *mask* holds at 0, in cells."""
    return (mask[0, 0] == 0).nonzero().double().mean(dim=0).tolist()


def test_a_carrier_made_with_no_obstacle_field_holds_the_mask_of_the_case() -> None:
    solver = _surrogate(CYLINDER)

    mask = _carrier(solver).obstacles[FLUID_MASK]

    walls = present(present(solver.obstacles).walls)
    assert mask.shape == (1, 1, GRID, GRID)
    assert mask.dtype == solver.numeric.dtype
    assert torch.equal(mask[0, 0] == 0, walls.bound_obstacles[0].geometry.mask.bool())
    assert _solid_centre(mask) == [8.0, 8.0]


def test_a_network_reads_the_mask_after_its_window_as_one_more_channel() -> None:
    solver = _surrogate(CYLINDER)
    probe = _Probe(sum(solver.output_channels))
    solver.register_module("network", probe)
    fields = _carrier(solver)

    solver.predict(fields)

    seen = present(probe.seen)
    assert solver.in_channels == solver.channels + 1
    assert seen.shape[1] == solver.channels + 1
    assert torch.equal(seen[:, -1:], fields.obstacles[FLUID_MASK].to(seen.dtype))
    assert float(seen[:, -1].min()) == 0.0


def test_a_network_that_reads_no_obstacle_has_no_obstacle_channel() -> None:
    solver = narrow(
        surrogate_for(
            CASE, "++surrogate.use_periodic_bc=false", *OBSERVABLES, model="fno"
        ),
        NetworkSurrogate,
    )

    assert solver.obstacles is None
    assert solver.in_channels == solver.channels
    assert FLUID_MASK not in _carrier(solver).obstacles


def test_a_network_refuses_a_carrier_that_holds_none_of_the_fields_it_reads() -> None:
    solver = _surrogate(CYLINDER)
    bare = Fields.build(
        catalog=solver.field_catalog, units=SOLVER_UNITS, normalization_type="none"
    )

    with pytest.raises(ValueError, match="reads the obstacle fields"):
        solver.append_obstacles(torch.zeros(1, solver.channels, 4, 4), bare)


def test_a_transformer_has_no_channel_to_read_a_mask_in() -> None:
    with pytest.raises(ValueError, match="reads no obstacle channel"):
        _surrogate(
            CYLINDER, "++surrogate.physics_scale=0.0577", model="kinetic_transformer"
        )


def test_a_surrogate_refuses_the_mask_of_a_continuum_immersed_obstacle() -> None:
    ibm = (
        "++case.obstacles=[{kind: Cylinder, enforcement: continuum_ibm, "
        "control_id: body, center: [0.5, 0.5], radius: 0.1, ibm: {delta: peskin_4, "
        "interior: blanked, thermal: none, stiffness: 1.0, marker_spacing: 1.0}}]"
    )

    with pytest.raises(ValueError, match="continuum immersed-boundary"):
        _surrogate(ibm)


def test_a_track_that_drives_an_obstacle_moves_the_mask_each_step() -> None:
    solver = _surrogate(CYLINDER, *SLIDE)
    fields = _carrier(solver)
    assert _solid_centre(fields.obstacles[FLUID_MASK]) == [8.0, 8.0]

    solver.eval()
    with torch.no_grad():
        solver(fields, pred_length=3)

    assert _solid_centre(fields.obstacles[FLUID_MASK]) == [11.0, 8.0]
    assert present(solver.obstacles).poses()["body"].center == (11.0, 8.0)


def test_a_surrogate_applies_the_obstacle_bindings_of_its_case_and_no_others() -> None:
    solver = _surrogate(CYLINDER, *SLIDE)
    config = present(
        compose_case(
            CASE, ("solver=surrogate", "surrogate=fno", *SLIDE), task="train_surrogate"
        ).runtime_control
    )
    assert [binding.target for binding in config.bindings] == [
        "obstacles.body.pose.center.x",
        "forcing.params.gain",
    ]

    hosted = present(solver.host_runtime_control(config))

    assert [binding.target for binding in hosted.bindings] == [
        "obstacles.body.pose.center.x"
    ]
    assert hosted.signals == []


def test_the_obstacles_return_to_where_a_checkpoint_had_them() -> None:
    solver = _surrogate(CYLINDER)
    obstacles = present(solver.obstacles)
    fields = _carrier(solver)
    start = obstacles.poses()

    obstacles.apply_poses(fields, centers={"body": {"x": 20.0}}, velocities=None)
    assert _solid_centre(fields.obstacles[FLUID_MASK]) == [20.0, 8.0]
    obstacles.restore(fields, start)

    assert _solid_centre(fields.obstacles[FLUID_MASK]) == [8.0, 8.0]


def test_a_wall_velocity_has_no_wall_to_act_on_in_a_surrogate() -> None:
    solver = _surrogate(CYLINDER)

    with pytest.raises(ValueError, match="no wall velocity to set"):
        present(solver.obstacles).apply_wall_velocities(
            _carrier(solver), {"body": {"x": 0.1}}
        )


def test_the_rollout_file_records_the_cells_the_obstacles_cover() -> None:
    solver = _surrogate(CYLINDER)

    solid = solver.recording_geometry().solid

    assert int(solid.sum()) == int(present(present(solver.obstacles).walls).solid.sum())
    assert bool(solid[8, 8])
