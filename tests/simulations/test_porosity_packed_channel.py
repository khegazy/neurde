# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
``porosity/packed_channel``: the LBM case of the chombo-crunch packed-channel
trajectories.

Its geometry (`kind: Mask`) and its first frame (`PackedChannelIC`) come
from one trajectory file; a small synthetic file stands in for the 2.3 GB ones.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from neurde.config.common.discretization import DiscretizationConfig
from neurde.io.rollout.geometry_metadata import recording_geometry_from_masks
from neurde.obstacles.geometry import Mask
from tests.support.cases import compose_case
from tests.support.external_rollout import ExternalFrame, ExternalRolloutWriter
from tests.support.lbm import lbm_solver
from tests.support.solvers import build_solver, rollout_from_case_initialize

NX, NY = 32, 16
INFLOW = 0.1
DROP = 0.5
CS2 = 1.0 / 3.0
SOLID = np.zeros((NX, NY), dtype=bool)
SOLID[12:15, 6:10] = True


@pytest.fixture(scope="module")
def trajectory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Uniform inflow and a linear pressure drop to 0 at the outlet, a block of
    solid."""
    path = tmp_path_factory.mktemp("porosity") / "seed_0001.h5"
    velocity = np.zeros((2, NX, NY))
    velocity[0] = np.where(SOLID, 0.0, INFLOW)
    pressure = np.broadcast_to(DROP * (1 - np.arange(NX) / (NX - 1))[:, None], (NX, NY))
    discretization = DiscretizationConfig.model_validate(
        {
            "spatial": {"type": "provided", "grid": [NX, NY], "resolution": 1.0},
            "temporal": {"type": "provided", "grid": 20, "resolution": 0.1},
        }
    )
    with ExternalRolloutWriter(
        path,
        discretization=discretization,
        io=None,
        attrs={},
        unit_labels={},
        geometry=recording_geometry_from_masks(solid=SOLID),
    ) as writer:
        for step in (0, 10):
            writer.write_frame(
                step,
                ExternalFrame(
                    time=0.1 * step,
                    observables={"velocity": velocity, "pressure": pressure[None]},
                    obstacles={"fluid_mask": (~SOLID).astype(np.float64)},
                ),
            )
    return path


def test_the_case_takes_its_geometry_and_first_frame_from_the_trajectory(
    trajectory: Path,
) -> None:
    """The disks are the file's solid cells, the velocity its own scaled to the
    lattice's freestream, and the density the one whose fluctuation is the scaled
    pressure: ``rho = 1 + (u_lattice / U)^2 p / c_s^2``."""
    run_cfg = compose_case(
        "porosity/packed_channel",
        [
            f"case.discretization.spatial.grid=[{NX},{NY}]",
            "case.discretization.temporal.grid=1",
            "case.initial_conditions.step=10",
            "case.physics.parameters.reynolds=2",
            "case.physics.parameters.mach=0.007",
            f"case.initial_conditions.path={trajectory}",
        ],
    )
    solver, discretization = build_solver(run_cfg)
    solver = lbm_solver(solver)
    [obstacle] = solver.obstacles.case.link_walls
    assert isinstance(obstacle, Mask)
    assert torch.equal(obstacle.mask, torch.from_numpy(SOLID))

    _, observables = rollout_from_case_initialize(
        solver, run_cfg, discretization, steps=1
    )
    speed = 0.007 * CS2**0.5
    ratio = speed / INFLOW
    velocity = observables["velocity"][0, :, -1]
    density = observables["density"][0, 0, -1]
    # One step from the frame, away from the walls: still the frame.
    assert float(velocity[0, 4:10, 3:13].mean()) == pytest.approx(speed, rel=1e-2)
    expected = 1.0 + ratio**2 * DROP * (1 - torch.arange(NX) / (NX - 1)) / CS2
    assert float(density[4:10, 3:13].mean()) == pytest.approx(
        float(expected[4:10].mean()), abs=2e-4
    )
    assert float(velocity[:, SOLID].abs().max()) < 1e-6


def flow(trajectory: Path, mach: str, dtype: str, *, shifted: bool) -> torch.Tensor:
    """The velocity and the density after 1000 steps of the case on the small
    channel."""
    run_cfg = compose_case(
        "porosity/packed_channel",
        [
            f"case.discretization.spatial.grid=[{NX},{NY}]",
            "case.discretization.temporal.grid=1000",
            "case.initial_conditions.step=10",
            "case.physics.parameters.reynolds=2",
            f"case.physics.parameters.mach={mach}",
            f"case.initial_conditions.path={trajectory}",
            f"precision.dtype={dtype}",
            *(["+case.solver.shifted_populations=true"] if shifted else []),
        ],
    )
    solver, discretization = build_solver(run_cfg)
    observables = rollout_from_case_initialize(
        solver, run_cfg, discretization, steps=1000
    )[1]
    return torch.cat(
        [observables["velocity"][0, :, -1], observables["density"][0, :, -1] - 1.0]
    ).double()


def test_a_shifted_channel_is_the_full_channel(trajectory: Path) -> None:
    """The inlet, the pressure outlet, the walls and the grains of the case, on the
    populations stored as ``f - w``: the same flow, to roundoff."""
    full = flow(trajectory, "0.007", "torch.float64", shifted=False)
    shifted = flow(trajectory, "0.007", "torch.float64", shifted=True)

    assert float((shifted - full).abs().max() / full.abs().max()) < 1e-11


@pytest.mark.slow
def test_the_shift_keeps_single_precision_on_the_flow_it_has_at_a_low_mach_number(
    trajectory: Path,
) -> None:
    """At Mach 0.0007 the density fluctuation is 2e-4: whole populations lose it to the
    rounding of a number near 1 (an error of 1e-2 in the velocity here), shifted ones do
    not."""
    reference = flow(trajectory, "0.0007", "torch.float64", shifted=False)

    def error(*, shifted: bool) -> float:
        single = flow(trajectory, "0.0007", "torch.float32", shifted=shifted)
        return float((single - reference).norm() / reference.norm())

    assert error(shifted=True) < 1e-3
    assert error(shifted=False) > 10 * error(shifted=True)
