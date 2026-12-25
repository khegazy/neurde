# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The MHD shock-tube cases
(`simulations/compressible_mhd/{ryu_jones_2a,torrilhon_tube}.yaml`).

The initializer paints a band of the left state in the right state of a periodic box.
The reference of the group holds the exact Riemann solution of each of the two
interfaces. The lattice carries the first to the second, to the numerical diffusion of
the scheme, and the error falls when the box grows.
"""

from __future__ import annotations

import math

import pytest
import torch
import yaml
from neurde.api.config import Project
from neurde.initialization.loader import run_initialize
from neurde.reference.group import load_group_field_reference
from neurde.reference.riemann.mhd_1d import MhdState, exact_mhd_riemann
from neurde.simulation.access import kinetic_solver_of
from simulations.compressible_mhd.initialize import MhdShockTubeIC
from tests.support.cases import compose_case
from tests.support.solvers import (
    build_solver,
    rollout_from_case_initialize,
    solver_default_dtype,
)

GROUP = "compressible_mhd"
GAMMA = 5.0 / 3.0
TUBES = ["ryu_jones_2a", "torrilhon_tube"]
ROWS = 4


def small(case: str, n: int, steps: int, *extra: str):
    run_cfg = compose_case(
        f"{GROUP}/{case}",
        (
            f"discretization.spatial.grid=[{n},{ROWS}]",
            f"discretization.temporal.grid={steps}",
            *extra,
        ),
    )
    return run_cfg, build_solver(run_cfg)[0]


def mesh(n: int) -> list[torch.Tensor]:
    return [
        torch.arange(n, dtype=torch.float64) + 0.5,
        torch.arange(ROWS, dtype=torch.float64) + 0.5,
    ]


def reference(case: str, n: int, t: float) -> dict[str, torch.Tensor]:
    module = load_group_field_reference(GROUP)
    assert module is not None
    fields = module.sample_field(mesh(n), t, case_id=case, gamma=GAMMA)
    assert fields is not None
    return fields


def tube(case: str) -> MhdShockTubeIC:
    """The block of ``initial_conditions`` of the case file, as the reference reads
    it."""
    path = Project.current().simulations / GROUP / f"{case}.yaml"
    return MhdShockTubeIC.model_validate(
        yaml.safe_load(path.read_text())["initial_conditions"]
    )


@pytest.mark.parametrize("case", TUBES)
def test_a_tube_case_paints_the_reference_at_time_zero(case: str) -> None:
    n = 32
    run_cfg, solver = small(case, n, 4)
    with torch.no_grad(), solver_default_dtype(solver):
        initial = run_initialize(
            kinetic_solver_of(solver), run_cfg, run_cfg.simulation.discretization
        )
    painted = initial.fields.observables
    exact = reference(case, n, 0.0)

    for name in ("density", "pressure"):
        torch.testing.assert_close(
            painted[name][0, 0], exact[name], rtol=0.0, atol=1e-13
        )
    for name in ("velocity", "magnetic_field"):
        torch.testing.assert_close(
            painted[name][0].movedim(0, -1), exact[name], rtol=0.0, atol=1e-13
        )


@pytest.mark.parametrize("case", TUBES)
def test_the_states_of_a_tube_are_scaled_so_that_the_fastest_wave_crosses_cfl(
    case: str,
) -> None:
    ic = tube(case)

    left, right, bx = ic.states(GAMMA)

    def fastest(state: MhdState) -> float:
        by, bz = state.transverse_field
        total = bx * bx + by * by + bz * bz
        sound = GAMMA * state.pressure / state.density
        alfven_n = bx * bx / state.density
        wave = (sound + total / state.density) ** 2 - 4.0 * sound * alfven_n
        fast = math.sqrt(0.5 * (sound + total / state.density + math.sqrt(wave)))
        return math.hypot(*state.velocity) + fast

    assert max(fastest(left), fastest(right)) == pytest.approx(ic.cfl, rel=1e-12)


@pytest.mark.parametrize("case", TUBES)
def test_the_reference_at_a_later_time_is_the_exact_solution_at_each_interface(
    case: str,
) -> None:
    """Each interface holds on its half of the box: the second is the problem (left,
    right) and the first is the problem (right, left)."""
    n, t = 64, 40.0
    ic = tube(case)
    left, right, bx = ic.states(GAMMA)
    x = mesh(n)[0]
    first, second = ic.interface * n, (1.0 - ic.interface) * n

    got = reference(case, n, t)

    after = exact_mhd_riemann(left, right, bx, GAMMA, x, second, t)
    before = exact_mhd_riemann(right, left, bx, GAMMA, x, first, t)
    assert after is not None and before is not None
    upper = x >= 0.5 * (first + second)
    for name in ("density", "pressure"):
        want = torch.where(upper, after[name], before[name])
        torch.testing.assert_close(got[name][:, 0], want, rtol=0.0, atol=1e-13)
    assert got["magnetic_field"].shape == (n, ROWS, 3)
    torch.testing.assert_close(
        got["magnetic_field"][..., 0],
        torch.full((n, ROWS), bx, dtype=torch.float64),
        rtol=0.0,
        atol=1e-15,
    )


def test_a_tube_without_the_out_of_plane_components_is_refused() -> None:
    run_cfg, solver = small("ryu_jones_2a", 16, 2, "~physics.parameters.dimension")

    with pytest.raises(ValueError, match="dimension: 3"):
        rollout_from_case_initialize(
            solver, run_cfg, run_cfg.simulation.discretization, steps=2
        )


def density_error(case: str, n: int, steps: int) -> float:
    """The mean absolute density error along the box, in the range of the exact
    density."""
    run_cfg, solver = small(case, n, steps)
    _, recorded = rollout_from_case_initialize(
        solver, run_cfg, run_cfg.simulation.discretization, steps=steps
    )
    want = reference(case, n, float(steps))["density"]
    got = recorded["density"][0, 0, -1].detach().cpu().to(torch.float64)
    return float((got - want).abs().mean() / (want.max() - want.min()))


def test_the_lattice_follows_the_exact_tube_and_the_error_falls_with_the_box() -> None:
    """
    The waves of the second interface cross the same fraction of the box at both sizes.

    The error is a few per cent at 128 cells, and about two thirds of it at 256 cells,
    as for a flow with discontinuities. A wrong reference would not fall.
    """
    coarse = density_error("ryu_jones_2a", 128, 375)
    fine = density_error("ryu_jones_2a", 256, 750)

    assert coarse < 0.03
    assert fine < 0.8 * coarse
