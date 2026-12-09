# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/runtime/control/regions.py`: named spatial regions an alarm reduces over."""

from __future__ import annotations

from pathlib import Path

import torch
from neurde.config.components.runtime_control import RuntimeControlConfig
from neurde.obstacles.loader import load_obstacles
from neurde.runtime.control.dd import alarm_region_local_mask
from neurde.runtime.control.engine import RuntimeControl
from neurde.runtime.control.monitors import evaluate_alarm
from neurde.solver.base import BaseSolver
from tests.support.contexts import CPU64
from tests.support.obstacles import write_box_stl
from tests.support.solvers import fresh_solver_for


def test_a_mesh_region_averages_the_cells_inside_its_surface(tmp_path: Path) -> None:
    stl = write_box_stl(tmp_path / "probe.stl", extents=(4.0, 4.0, 4.0))
    solver = fresh_solver_for("testing/control_steady_stop")
    control = RuntimeControl.from_config(
        RuntimeControlConfig.model_validate(
            {
                "alarm_regions": {
                    "probe": {
                        "type": "mesh",
                        "path": str(stl),
                        "translate": [2.0, 2.0, 0.0],
                        "exp_dir": str(tmp_path),
                    }
                },
                "alarms": {
                    "probe_p": {
                        "region": "probe",
                        "quantity": "density",
                        "reduce": "mean",
                        "mask": "all",
                    }
                },
            }
        )
    )
    assert control is not None
    density = torch.ones(1, 1, 8, 8, dtype=torch.float64)
    density[0, 0, 1:4, 1:4] = 3.0

    value = evaluate_alarm(
        control.alarms["probe_p"],
        solver,
        {"density": density},
        accepted_step=1,
        snapshots={},
    )
    again = evaluate_alarm(
        control.alarms["probe_p"],
        solver,
        {"density": density},
        accepted_step=2,
        snapshots={},
    )

    # The probe covers the raised block and some ambient, so the mean sits between.
    assert value is not None and 1.0 < value < 3.0
    assert again == value


CELL = 0.01
"""The length of a cell of the scaled-SI variant: the case authors lengths, not cells."""


def region_mask(solver: BaseSolver, region: dict[str, object], shape: tuple[int, ...]):
    """The mask of one authored alarm region over a field of *shape* spatial cells."""
    control = RuntimeControl.from_config(
        RuntimeControlConfig.model_validate({"alarm_regions": {"r": region}})
    )
    assert control is not None
    return alarm_region_local_mask(
        control.alarm_regions["r"], solver, torch.zeros(1, 1, *shape)
    )


def obstacle_mask(entry: dict[str, object], shape: tuple[int, ...]) -> torch.Tensor:
    """The mask of the same shape authored as an obstacle of the case."""
    loaded = load_obstacles(
        [{"enforcement": "link_wall", **entry}],
        spatial_grid=shape,
        cell_size=CELL,
        numeric=CPU64,
    )
    return loaded.link_walls[0].mask


def test_a_box_region_in_case_lengths_selects_the_cells_of_the_box_obstacle() -> None:
    solver = fresh_solver_for("testing/control_steady_stop", variant="SI_scaled")
    low, high = [0.03, 0.05], [0.07, 0.09]

    region = region_mask(solver, {"type": "box", "low": low, "high": high}, (16, 16))
    solid = obstacle_mask({"kind": "Box", "low": low, "high": high}, (16, 16))

    assert torch.equal(region, solid)
    assert region.sum() == 5 * 5
    assert region[3:8, 5:10].all()


def test_a_point_region_in_case_lengths_is_the_cell_that_holds_the_position() -> None:
    solver = fresh_solver_for("testing/control_steady_stop", variant="SI_scaled")
    middle = [12.5 * CELL, 5.5 * CELL]

    region = region_mask(solver, {"type": "point", "at": middle}, (16, 16))
    sliver = obstacle_mask(
        {"kind": "Cylinder", "center": middle, "radius": 0.4 * CELL}, (16, 16)
    )

    assert torch.equal(region, sliver)
    assert region.nonzero().tolist() == [[12, 5]]


def test_a_mesh_region_in_case_lengths_selects_the_cells_of_the_mesh_obstacle(
    tmp_path: Path,
) -> None:
    stl = write_box_stl(tmp_path / "probe.stl", extents=(4.0, 4.0, 4.0))
    solver = fresh_solver_for("testing/control_steady_stop", variant="SI_scaled")
    placement = {
        "path": str(stl),
        "translate": [0.06, 0.05, 0.0],
        "scale": CELL,
        "exp_dir": str(tmp_path),
    }

    region = region_mask(solver, {"type": "mesh", **placement}, (16, 16))
    solid = obstacle_mask({"kind": "Mesh", **placement}, (16, 16))

    assert torch.equal(region, solid)
    cells = region.nonzero()
    assert cells.min(dim=0).values.tolist() == [4, 3]
    # A box of 4 cells from 4 to 8 holds the cells 4 to 7: a centre on the high face
    # is not inside.
    assert cells.max(dim=0).values.tolist() == [7, 6]
