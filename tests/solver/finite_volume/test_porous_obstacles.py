# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
An obstacle at rest in a porous medium, on both steps.

In a uniform medium at low Reynolds number the volume-averaged equations are the clear fluid's
for the superficial velocity (``eps`` multiplies the pressure force and the inertia, and the
pressure takes the first up and divides it by the second: ``d_t v = -eps grad(p) / rho + nu
lap(v) + G`` with ``div(v) = 0``), so a wall or an immersed body at rest sees the same flow as
in a clear fluid. That ties the medium to the obstacle on each step, and the two steps to each
other: each gives its clear flow back, and their difference is the one they have in a clear
fluid (``test_porous_medium`` and the lattice step's tests hold the non-uniform medium).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from neurde.simulation.access import kinetic_solver_of
from tests.support.cases import compose_case
from tests.support.finite_volume_porous import (
    DTYPE,
    rolled,
    state_of,
    steps_for,
)
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.porous import porosity_file
from tests.support.solvers import (
    build_finite_volume,
    build_solver,
    rollout_from_observables,
)

N = 48
EPS = 0.5
HORIZON = 20.0
BODY = {
    "link wall": (
        "++case.obstacles=[{kind: Cylinder, enforcement: link_wall, control_id: body, "
        "center: [24.0, 24.0], radius: 6.0, wall: {type: solid_wall, "
        "momentum: stationary_noslip}}]"
    ),
    "immersed": (
        "++case.obstacles=[{kind: Cylinder, enforcement: continuum_ibm, control_id: body, "
        "center: [24.0, 24.0], radius: 6.0, ibm: {delta: peskin_4, "
        "interior: fluid, marker_spacing: 1.0}}]"
    ),
}
FLOW = (
    "++case.physics.parameters.mach=0.05",
    "++case.physics.parameters.reynolds=50",
    "++case.physics.forcing_term={type: constant, force: [1e-3, 0.0]}",
)
X, Y = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
OUTSIDE = (X - 23.5) ** 2 + (Y - 23.5) ** 2 > 8.0**2
"""The cells beyond a ring around the body: its solid cells hold what each step leaves
there."""


def medium(tmp_path: Path, porosity: float | None) -> tuple[str, ...]:
    if porosity is None:
        return ()
    path = porosity_file(tmp_path / "porosity.h5", np.full((N, N), porosity))
    return (f"++case.porous_medium={{path: {path}}}",)


def finite_volume_flow(tmp_path: Path, body: str, porosity: float | None) -> np.ndarray:
    run_cfg = compose_case(
        "testing/finite_volume_weakly_compressible_2d",
        [
            f"++case.discretization.spatial.grid=[{N},{N}]",
            f"++case.discretization.spatial.length=[{N}.0,{N}.0]",
            f"++case.discretization.temporal.grid={steps_for(HORIZON)}",
            *FLOW,
            body,
            *medium(tmp_path, porosity),
        ],
    )
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    field = np.full((N, N), 1.0 if porosity is None else porosity)
    state = state_of(solver, field)
    if porosity is None:
        state = {k: v for k, v in state.items() if k != "pressure"} | {
            "pressure": torch.zeros_like(state["density"])
        }
    _, record = rolled(solver, run_cfg, state, steps_for(HORIZON))
    return record["velocity"][0].numpy()


def lattice_flow(tmp_path: Path, body: str, porosity: float | None) -> np.ndarray:
    run_cfg = compose_case(
        "doubly_periodic/shear_layer",
        [
            f"case.discretization.spatial.grid=[{N},{N}]",
            f"case.discretization.temporal.grid={int(HORIZON)}",
            *FLOW,
            body,
            *medium(tmp_path, porosity),
        ],
    )
    solver, _ = build_solver(run_cfg)
    solver = kinetic_solver_of(solver)
    density = torch.ones(1, 1, N, N, dtype=DTYPE)
    temperature = float(solver.lattice.reference_temperature)
    observables = {
        "density": density,
        "velocity": torch.zeros(1, 2, N, N, dtype=DTYPE),
        "pressure": torch.zeros_like(density),
        "temperature": torch.full_like(density, temperature),
    }
    record = rollout_from_observables(solver, observables, steps=int(HORIZON))
    velocity = record["velocity"][0].numpy()
    return velocity[:, -1] if velocity.ndim == 4 else velocity


def distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm((a - b)[:, OUTSIDE]) / np.linalg.norm(b[:, OUTSIDE]))


@pytest.mark.parametrize("body", BODY, ids=tuple(BODY))
def test_an_obstacle_at_rest_in_a_uniform_medium_sees_the_clear_flow_on_both_steps(
    tmp_path: Path, body: str
) -> None:
    sub = {name: tmp_path / name for name in ("finite_volume", "lbm")}
    for directory in sub.values():
        directory.mkdir()
    finite_volume_clear = finite_volume_flow(sub["finite_volume"], BODY[body], None)
    finite_volume_medium = finite_volume_flow(sub["finite_volume"], BODY[body], EPS)
    lattice_clear = lattice_flow(sub["lbm"], BODY[body], None)
    lattice_medium = lattice_flow(sub["lbm"], BODY[body], EPS)

    assert distance(finite_volume_medium, finite_volume_clear) < 5e-3
    assert distance(lattice_medium, lattice_clear) < 5e-3
    assert distance(finite_volume_medium, lattice_medium) < 2e-2
    assert (
        abs(
            distance(finite_volume_medium, lattice_medium)
            - distance(finite_volume_clear, lattice_clear)
        )
        < 5e-3
    )
