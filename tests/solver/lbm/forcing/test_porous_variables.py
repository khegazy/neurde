# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The pore variables of a porous medium in the LBM.

The populations carry the mass per bulk volume ``eps rho`` and the pore velocity
``u / eps``, and a case states the superficial variables. The volume-averaged momentum
equation [@Whitaker1969] is then the equation of a duct of area ``eps``, and the plain
isothermal LBM solves it with the force ``p grad(eps)`` of the walls of the pores
(:meth:`~neurde.porous.physics.LBMPorousPhysics.wall_force`) and the medium at rest held by the
offset of the stream (:meth:`~neurde.solver.lbm.solver.LBMSolver.build_rest_offset`).

The pieces are pinned where they act (the variables of a seed and of a record, the check of
the pore velocity, a flow in a uniform medium) and together, against the volume-averaged model
solved pseudo-spectrally (``tests/support/porous.py``). The pressure of a medium that varies
is pinned in ``test_porous_pressure.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import torch
from neurde.fields import Fields
from neurde.initialization.loader import run_initialize
from neurde.porous.physics import LBMPorousPhysics
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.lbm.solver import LBMSolver
from tests.support.assertions import narrow
from tests.support.cases import compose_case
from tests.support.lbm import lbm_solver
from tests.support.porous import (
    edge_porosity,
    generalized_flow,
    porosity_file,
    vorticity,
)
from tests.support.solvers import (
    build_solver,
    rollout_from_case_initialize,
    solver_default_dtype,
)

CASE = "doubly_periodic/shear_layer"
"""A periodic double shear layer, the entropic collision and closure by default."""
POLYNOMIAL = (
    "collision@case.collision=bgk",
    "++case.equilibrium_closure.F=polynomial",
    "++case.collision.stabilizer=null",
)
KBC = (
    "++case.equilibrium_closure.F=entropic",
    "collision@case.collision=kbc",
    "++case.collision.stabilizer=null",
    "++case.collision.stabilizer={type: kbc}",
)
COLLISIONS = {"bgk": POLYNOMIAL, "entropic_bgk": (), "kbc": KBC}
"""The overrides that put each collision, with the closure it works on, on the case."""
EVERY_COLLISION = {
    **COLLISIONS,
    "mrt": ("collision@case.collision=mrt", *POLYNOMIAL[1:]),
    "regularized": ("collision@case.collision=regularized", *POLYNOMIAL[1:]),
    "recursive_regularized": (
        "collision@case.collision=recursive_regularized",
        *POLYNOMIAL[1:],
    ),
    "hrr": ("collision@case.collision=hrr", *POLYNOMIAL[1:]),
    "kbc_central": (
        "++case.equilibrium_closure.F=entropic",
        "collision@case.collision=kbc_central",
        "++case.collision.stabilizer=null",
        "++case.collision.stabilizer={type: kbc}",
    ),
}
"""Every collision that relaxes the departure from an equilibrium, for the fixed
point."""
CLOSURES = {"polynomial": POLYNOMIAL, "entropic": ()}
TEMPERATURE = 1 / 3
GRID = 16


def medium_solver(
    eps: float, extra: Sequence[str] = (), *, grid: int = GRID
) -> LBMSolver:
    """The LBM solver of the periodic case on a *grid*-cell square, in a medium of
    porosity *eps* with *extra* overrides."""
    run_cfg = compose_case(
        CASE,
        [
            f"case.discretization.spatial.grid=[{grid},{grid}]",
            f"++case.porous_medium={{value: {eps}}}",
            *extra,
        ],
    )
    solver, _ = build_solver(run_cfg)
    return lbm_solver(solver)


def flow_fields(solver: LBMSolver, speed: float) -> Fields:
    """A carrier with a random density and velocity of size *speed*, and their
    equilibrium filled in."""
    generator = torch.Generator().manual_seed(7)
    shape = (1, 1, GRID, GRID)
    dtype = solver.numeric.dtype
    fields = solver.make_fields(
        observables={
            "density": 1 + 0.02 * torch.randn(shape, generator=generator, dtype=dtype),
            "velocity": speed
            * torch.randn((1, 2, GRID, GRID), generator=generator, dtype=dtype),
            "temperature": torch.full(shape, TEMPERATURE, dtype=dtype),
        },
        units="lattice",
    )
    solver.equilibria["F"](fields)
    return fields


def stress(populations: torch.Tensor, solver: LBMSolver) -> torch.Tensor:
    """``sum_i c c f_i``, ``(B, 2, 2, *spatial)``."""
    c = solver.lattice.velocities.to(populations)
    return torch.einsum("zq...,qa,qc->zac...", populations, c, c)


@pytest.mark.parametrize("collision", EVERY_COLLISION)
def test_a_uniform_flow_in_a_uniform_medium_is_a_fixed_point_of_every_collision(
    collision: str,
) -> None:
    """
    The populations are ``Feq``, which has the inertia of the medium: one step leaves
    them where they are.

    A collision that relaxes the inertia by a rate of its own for a mode (KBC's trace,
    MRT's and the recursive regularized collision's ghost modes) would change them by an
    isotropic stress, which a varying medium turns into a force.
    """
    n, steps = 16, 3
    run_cfg = compose_case(
        CASE,
        [
            *EVERY_COLLISION[collision],
            f"case.discretization.spatial.grid=[{n},{n}]",
            f"case.discretization.temporal.grid={steps}",
            "case.physics.parameters.mach=0.1",
            "++case.initial_conditions.lambda=30",
            "++case.porous_medium={value: 0.5}",
        ],
    )
    solver, discretization = build_solver(run_cfg)
    solver = kinetic_solver_of(solver)
    with torch.no_grad(), solver_default_dtype(solver):
        observables = dict(
            run_initialize(solver, run_cfg, discretization).fields.observables
        )
        observables["density"] = torch.ones_like(observables["density"])
        velocity = torch.zeros_like(observables["velocity"])
        velocity[:, 0], velocity[:, 1] = 0.05, 0.03
        observables["velocity"] = velocity
        fields = solver.seed_populations_from_observables(
            solver.make_fields(observables=observables, units="lattice")
        )
        before = fields.dists["F"].clone()
        forecast = solver(
            fields, pred_length=steps, save_results=False, record_forecast=True
        )
        after = forecast.dists["F"][:, :, -1]
    assert float((after - before).abs().max() / before.abs().max()) < 1e-13


def test_a_seed_carries_the_pore_variables_and_a_record_leaves_in_the_stated_ones() -> (
    None
):
    """
    A case states the superficial density ``rho_0 + eps p / c_s^2`` and velocity.

    The
    populations carry the mass ``eps rho`` and the velocity ``u / eps``, and the record
    gives the stated ones back.
    """
    eps = 0.5
    solver = medium_solver(eps)
    physics = solver.physics
    reference = float(physics.physics_parameters.reference.density)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = flow_fields(solver, 0.05)
        stated = {name: value.clone() for name, value in fields.observables.items()}
        solver.to_pore_variables(fields)
        mass, pore = fields.observables["density"], fields.observables["velocity"]
        torch.testing.assert_close(mass, stated["density"] - (1.0 - eps) * reference)
        torch.testing.assert_close(pore, stated["velocity"] / eps)
        recorded = solver.recorded(fields).observables
    torch.testing.assert_close(recorded["density"], stated["density"])
    torch.testing.assert_close(recorded["velocity"], stated["velocity"])


def test_a_clear_run_has_no_state_equilibrium() -> None:
    """
    Without a medium and without a force the equilibrium on the carrier is the state's:

    there is nothing to hand a collision.
    """
    run_cfg = compose_case(CASE, [f"case.discretization.spatial.grid=[{GRID},{GRID}]"])
    solver, _ = build_solver(run_cfg)
    solver = lbm_solver(solver)
    with torch.no_grad(), solver_default_dtype(solver):
        assert solver.populations_equilibrium(flow_fields(solver, 0.05)) is None


@pytest.mark.parametrize(
    "case",
    ["testing/minimal_mhd"],
)
def test_a_medium_is_refused_by_a_physics_with_no_porous_variant(case: str) -> None:
    """
    A magnetic population has no porous variant:

    the run is refused at build, saying why.
    """
    run_cfg = compose_case(case, ["++case.porous_medium={value: 0.5}"])
    with pytest.raises(ValueError, match="has no porous variant"):
        build_solver(run_cfg)


def test_the_pore_velocity_is_checked_against_the_sound_speed() -> None:
    """
    The cells hold the pore velocity ``u / eps``, which is the speed of the populations:

    a pore flow of 0.12 is past the accuracy WARN of 0.1, and the check reads it as it
    is.
    """
    solver = medium_solver(0.5)
    physics = solver.physics
    with torch.no_grad(), solver_default_dtype(solver):
        fields = flow_fields(solver, 0.0)
        fields.observables["velocity"] = torch.full_like(
            fields.observables["velocity"], 0.12 / 2**0.5
        )
        assert fields.observables["porosity"].amax() == 0.5
        rows = {row.name: row for row in physics.rollout_checks(fields)}
    assert rows["u_pore"].status == "WARN"
    assert rows["u_pore"].value == pytest.approx(0.12)


def double_shear(
    collision: Sequence[str],
    eps: np.ndarray,
    tmp_path: Path,
    *,
    steps: int,
    reynolds: float,
    alternative: Literal["clear", "gradient"],
) -> tuple[float, float]:
    """
    ``(LBM error, distance to the alternative)`` of the vorticity after *steps* steps,
    against the volume-averaged model started from the same state, for the porosity
    field *eps* ``(n, n)``.

    The second is how far the model is from what the LBM would do without what is under
    test: *alternative* ``"clear"`` is the flow with the inertia of clear fluid, and
    ``"gradient"`` the model with Guo and Zhao's pressure force ``-grad(eps p)`` for
    ``-eps grad(p)``. An LBM without the term is that far from the model.
    """
    n = eps.shape[0]
    medium = (
        f"{{value: {float(eps[0, 0])}}}"
        if np.ptp(eps) == 0
        else f"{{path: {porosity_file(tmp_path / 'porosity.h5', eps)}}}"
    )
    run_cfg = compose_case(
        CASE,
        [
            *collision,
            f"case.discretization.spatial.grid=[{n},{n}]",
            f"case.discretization.temporal.grid={steps}",
            "case.physics.parameters.mach=0.05",
            f"case.physics.parameters.reynolds={reynolds}",
            "++case.initial_conditions.lambda=30",
            f"++case.porous_medium={medium}",
        ],
    )
    solver, discretization = build_solver(run_cfg)
    viscosity = float(lbm_solver(solver).physics.require_kinematic_viscosity_lattice())
    with torch.no_grad():
        initial = run_initialize(kinetic_solver_of(solver), run_cfg, discretization)
    start = initial.fields.observables["velocity"][0].detach().numpy().copy()
    _, recorded = rollout_from_case_initialize(
        solver, run_cfg, discretization, steps=steps
    )
    final = recorded["velocity"][0, :, -1].numpy()
    reference = vorticity(
        generalized_flow(start, eps, viscosity=viscosity, steps=steps)
    )
    other = vorticity(
        generalized_flow(
            start,
            np.ones_like(eps) if alternative == "clear" else eps,
            viscosity=viscosity,
            steps=steps,
            pressure="medium" if alternative == "clear" else "gradient",
        )
    )
    scale = np.linalg.norm(reference)
    return (
        float(np.linalg.norm(vorticity(final) - reference) / scale),
        float(np.linalg.norm(other - reference) / scale),
    )


@pytest.mark.parametrize("collision", COLLISIONS)
def test_a_uniform_medium_follows_the_generalized_model(
    collision: str, tmp_path: Path
) -> None:
    """Every collision is within a third of the way to the flow without the medium's
    inertia (the entropic and KBC ones on a populations' stress that is not their
    equilibrium's, and with no drag law to give a collision a state equilibrium)."""
    error, without = double_shear(
        COLLISIONS[collision],
        np.full((64, 64), 0.5),
        tmp_path,
        steps=500,
        reynolds=2000.0,
        alternative="clear",
    )
    assert error < without / 3


@pytest.mark.parametrize("collision", COLLISIONS)
def test_a_varying_medium_follows_the_generalized_model(
    collision: str, tmp_path: Path
) -> None:
    """A porosity with ramps four cells wide (0.9 to 0.4) is within a third of the way
    to the model with the pressure force of Guo and Zhao's equation: the force of the
    fluid's own pressure, ``-eps grad(p)``, is what the LBM follows (``p' grad(ln eps)``
    on top of the pressure of its populations)."""
    n = 64
    error, without = double_shear(
        COLLISIONS[collision],
        np.ones((n, n)) * edge_porosity(n, 4.0)[:, None],
        tmp_path,
        steps=500,
        reynolds=200.0,
        alternative="gradient",
    )
    assert error < without / 3


def test_the_porosity_of_the_medium_is_read_from_the_grid_on_the_lattice_step() -> None:
    """The same porosity field that the grid holds, and none in a clear run."""
    eps = 0.5
    solver = medium_solver(eps)
    physics = narrow(solver.physics, LBMPorousPhysics)

    porosity = physics.medium_porosity()

    assert porosity is not None
    assert porosity.shape[2:] == tuple(solver.context.grid.counts)
    torch.testing.assert_close(porosity, torch.full_like(porosity, eps))
