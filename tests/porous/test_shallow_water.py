# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Shallow water in a plan-view porous medium, on both solvers
(`neurde/porous/schemes/shallow_water.py`).

A medium of porosity ``eps`` is a channel of width ``eps``. The depth-averaged equations in
a channel of varying width have the mass ``eps h`` and the momentum flux
``eps (h u u + g h^2 / 2)``, and the walls take the force ``g h^2 grad(eps) / 2``. Two
oracles follow. A lake at rest, the depth uniform and the water still, is a solution for any
``eps(x)``. A long wave that meets a step in the width is transmitted and reflected as it is
in a duct whose area steps from ``eps_1`` to ``eps_2``: the elevation ratios are
``2 eps_1 / (eps_1 + eps_2)`` and ``(eps_1 - eps_2) / (eps_1 + eps_2)``.

The finite-volume step runs the case ``shallow_water/finite_volume_wave`` and the lattice step the case
``testing/minimal_swe``, whose pressure split is ``lattice``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest
import torch
from neurde.initialization.context import InitializeContext
from neurde.initialization.loader import stage_boundary
from neurde.porous.physics import PorousPhysics
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base.kinetic_solver import KineticSolver
from tests.support.assertions import narrow
from tests.support.cases import compose_case
from tests.support.porous import porosity_file
from tests.support.solvers import build_solver, recorded, solver_default_dtype

if TYPE_CHECKING:
    from pathlib import Path

    from neurde.config.run_models import NeurdeRunConfig

type Family = Literal["finite_volume", "lbm"]

DTYPE = torch.float64
FAMILIES: tuple[Family, ...] = ("finite_volume", "lbm")
GRAVITY: dict[Family, float] = {"finite_volume": 2.0, "lbm": 0.2}
"""The ``gravity`` of each family, in lattice units: the finite-volume step holds the
depth on the Gauss-Hermite nodes, where the water is at home near ``g h = 2``."""
CELERITY = {family: (GRAVITY[family] * 1.0) ** 0.5 for family in FAMILIES}
"""The wave speed ``sqrt(g h)`` at the depth one."""
LAKE_STEPS: dict[Family, int] = {"finite_volume": 60, "lbm": 200}
"""The steps that a lake at rest takes."""
WAVE_STEPS: dict[Family, int] = {"finite_volume": 420, "lbm": 90}
"""The steps that a pulse takes to cross the step in the width and move on: about 30
lattice times on the finite-volume step (``cfl`` 0.15) and a lattice time each on the
lattice step."""
TRANSMITTED: dict[Family, float] = {"finite_volume": 0.03, "lbm": 0.04}
REFLECTED: dict[Family, float] = {"finite_volume": 0.08, "lbm": 0.06}
"""The relative tolerance of each ratio: the scheme dissipates and disperses a pulse a few
percent over the run, and the sharp step is one cell."""


def swe_medium_run(
    tmp_path: Path, porosity: np.ndarray, steps: int, family: Family
) -> tuple[KineticSolver, NeurdeRunConfig]:
    """A built shallow-water solver of *family* and its run over the porosity *porosity*
    ``(nx, ny)``, with *steps* accepted steps and a viscosity small enough to leave a
    wave alone."""
    nx, ny = porosity.shape
    path = porosity_file(tmp_path / "porosity.h5", porosity)
    common = [
        f"++case.discretization.spatial.grid=[{nx},{ny}]",
        f"++case.discretization.temporal.grid={steps}",
        f"++case.porous_medium={{path: {path}}}",
        "++case.initial_conditions={}",
    ]
    if family == "finite_volume":
        run_cfg = compose_case(
            "shallow_water/finite_volume_wave",
            [
                *common,
                f"++case.discretization.spatial.length=[{nx}.0,{ny}.0]",
                f"++case.physics.parameters.gravity={GRAVITY[family]}",
                "++case.physics.parameters.kinematic_viscosity=0.002",
            ],
        )
    else:
        run_cfg = compose_case(
            "testing/minimal_swe", [*common, "case.physics.parameters.reynolds=10000"]
        )
    return narrow(kinetic_solver_of(build_solver(run_cfg)[0]), KineticSolver), run_cfg


def rolled_depth(
    solver: KineticSolver,
    run_cfg: NeurdeRunConfig,
    depth: torch.Tensor,
    velocity: torch.Tensor,
    family: Family,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The depth ``(nx, ny)`` and the superficial velocity ``(2, nx, ny)`` that the run
    reaches from the stated *depth* ``(nx, ny)`` and *velocity* ``(2, nx, ny)``, in the
    variables a case states them in."""
    state = {
        "height": depth[None, None],
        "velocity": velocity[None],
        "temperature": 0.5 * GRAVITY[family] * depth[None, None],
    }
    steps = run_cfg.case.discretization.temporal.grid
    with torch.no_grad(), solver_default_dtype(solver):
        fields = solver.make_fields(
            observables=solver.to_solver_units(state), units="lattice"
        )
        fields = stage_boundary(
            fields, InitializeContext.from_run(run_cfg, None), solver=solver
        )
        fields = solver.seed_populations_from_observables(fields)
        forecast = solver(fields, pred_length=steps, save_results=False)
        observables = recorded(solver.recorded(forecast))[1]
    return observables["height"][0, 0], observables["velocity"][0]


def test_the_pore_variables_of_a_depth_are_its_own_and_come_back(
    tmp_path: Path,
) -> None:
    """The mass per bulk area is ``eps h`` and the pore velocity ``u / eps``."""
    porosity = np.linspace(0.4, 0.9, 16 * 4).reshape(16, 4)
    solver, _ = swe_medium_run(tmp_path, porosity, 1, "finite_volume")
    physics = narrow(solver.physics, PorousPhysics)
    eps = torch.tensor(porosity, dtype=DTYPE)[None, None]
    depth = 1.0 + 0.1 * torch.rand(1, 1, 16, 4, dtype=DTYPE)
    velocity = 0.05 * torch.rand(1, 2, 16, 4, dtype=DTYPE)

    mass, pore = physics.pore_variables(depth, velocity, eps)

    torch.testing.assert_close(mass, eps * depth)
    torch.testing.assert_close(pore, velocity / eps)
    back = physics.superficial_variables(mass, pore, eps)
    torch.testing.assert_close(back[0], depth)
    torch.testing.assert_close(back[1], velocity)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("profile", ["smooth", "step"])
def test_a_lake_at_rest_over_a_varying_porosity_stays_at_rest(
    tmp_path: Path, profile: str, family: Family
) -> None:
    """
    The pressure of the water on the walls of the channel, ``g h^2 grad(eps) / 2``, is
    the pressure that the width gives its flux. A uniform depth with no flow has none to
    move it, and the state holds to round-off.

    On the finite-volume step the temperature ``g h / 2`` of a cell is that of the
    depth of its water and not of the mass ``eps h`` that it carries. On the lattice step
    the stream moves the mass ``eps H`` of the lake, and the offset of the stream holds it.
    """
    nx, ny = 48, 8
    x = (np.arange(nx) + 0.5) / nx
    if profile == "smooth":
        porosity = 0.75 + 0.2 * np.sin(2 * np.pi * x)
    else:
        porosity = np.where(x < 0.5, 0.9, 0.5)
    solver, run_cfg = swe_medium_run(
        tmp_path, np.tile(porosity[:, None], (1, ny)), LAKE_STEPS[family], family
    )

    depth, velocity = rolled_depth(
        solver,
        run_cfg,
        torch.ones(nx, ny, dtype=DTYPE),
        torch.zeros(2, nx, ny, dtype=DTYPE),
        family,
    )

    assert float((depth - 1.0).abs().max()) < 1e-12
    assert float(velocity.abs().max()) < 1e-12


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(("narrow_side", "wide_side"), [(0.5, 0.9), (0.9, 0.5)])
def test_a_long_wave_across_a_step_in_width_is_transmitted_and_reflected_by_it(
    tmp_path: Path, narrow_side: float, wide_side: float, family: Family
) -> None:
    """
    A pulse of 1e-3 of the depth, going right in a medium of porosity ``eps_1``, meets a
    step to ``eps_2`` at the middle of the strip. The elevation that goes on is.

    ``2 eps_1 / (eps_1 + eps_2)`` of the pulse, and the elevation that comes back is
    ``(eps_1 - eps_2) / (eps_1 + eps_2)`` of it, as in a duct whose area steps. The scheme
    dissipates a pulse a few percent over the run, so the ratios hold to that. The mass
    ``sum(eps h)`` is the one of the start.
    """
    nx, ny, step_at = 96, 4, 48
    eps_1, eps_2 = narrow_side, wide_side
    porosity = np.where(np.arange(nx) < step_at, eps_1, eps_2)
    solver, run_cfg = swe_medium_run(
        tmp_path, np.tile(porosity[:, None], (1, ny)), WAVE_STEPS[family], family
    )
    amplitude, width, centre = 1e-3, 5.0, 24.0
    x = torch.arange(nx, dtype=DTYPE) + 0.5
    elevation = amplitude * torch.exp(-0.5 * ((x - centre) / width) ** 2)
    depth = 1.0 + elevation
    # a wave that goes right in the first medium: pore velocity c eta / h, superficial eps_1 times it
    speed = eps_1 * CELERITY[family] * elevation / depth
    velocity = torch.zeros(2, nx, ny, dtype=DTYPE)
    velocity[0] = speed[:, None]

    final, _ = rolled_depth(
        solver, run_cfg, depth[:, None].expand(nx, ny).contiguous(), velocity, family
    )

    profile = final[:, 0] - 1.0
    transmitted = float(profile[step_at:].max()) / amplitude
    reflected_wave = profile[:step_at]
    reflected = (
        float(reflected_wave.max()) if eps_1 > eps_2 else float(reflected_wave.min())
    ) / amplitude
    mass = float((torch.tensor(porosity, dtype=DTYPE) * final[:, 0]).sum())
    start = float((torch.tensor(porosity, dtype=DTYPE) * depth).sum())
    assert transmitted == pytest.approx(
        2 * eps_1 / (eps_1 + eps_2), rel=TRANSMITTED[family]
    )
    assert reflected == pytest.approx(
        (eps_1 - eps_2) / (eps_1 + eps_2), rel=REFLECTED[family]
    )
    assert mass == pytest.approx(start, rel=1e-8)


def test_the_hydrostatic_split_is_refused_in_a_medium_on_the_lattice_step(
    tmp_path: Path,
) -> None:
    """The ``hydrostatic`` split puts ``g h`` in the equilibrium, where a porosity
    enters the closure, and the lattice step does not have that form."""
    path = porosity_file(tmp_path / "porosity.h5", np.full((16, 4), 0.7))
    run_cfg = compose_case(
        "shallow_water/lbm_inertial",
        [
            "++case.discretization.spatial.grid=[16,4]",
            f"++case.porous_medium={{path: {path}}}",
        ],
    )

    with pytest.raises(NotImplementedError, match="pressure_split: lattice"):
        build_solver(run_cfg)
