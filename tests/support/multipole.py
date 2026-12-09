# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A multipole source stepped in a quiet periodic box, on each physics that carries it.

The shared setup of the tests that follow a source's field: the physics, the box, and
the fluid at rest (or in a uniform flow) it starts from.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from neurde.config.common.sources import MultipoleSourceConfig, MultipoleSourceType
from neurde.lattice import Lattice
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.lbm.solver import LBMSolver
from tests.support.cases import compose_case, set_multipole_sources
from tests.support.solvers import (
    build_solver,
    rollout_from_observables,
    solver_default_dtype,
)

GRID = 129
CENTER = GRID // 2

PHYSICS = {
    "acoustic": ("acoustic/dipole", []),
    "weakly_compressible": (
        "testing/minimal_weakly",
        [
            "collision@case.collision=bgk",
            "++case.collision.stabilizer=null",
            "case.physics.parameters.reynolds=5000",
        ],
    ),
    "weakly_compressible_entropic": (
        "testing/minimal_weakly",
        ["case.physics.parameters.reynolds=5000"],
    ),
}
"""A quiet case of each physics and collision that carries the sources."""


def sinusoidal_source(
    source_type: MultipoleSourceType,
    *,
    amplitude: float,
    omega: float,
    width: float,
    ramp_periods: float = 2.0,
    direction: list[float] | None = None,
) -> MultipoleSourceConfig:
    """A source at the box centre whose gain is a sinusoid of angular frequency *omega*,
    ramped in over *ramp_periods* periods: the time dependence a source gets from a
    ``drive:`` block."""
    return MultipoleSourceConfig(
        type=source_type,
        control_id="source",
        position=[CENTER + 0.5, CENTER + 0.5],  # the middle of the cell
        amplitude=amplitude,
        width=width,
        direction=direction,
        drive={
            "gain": {"type": "sinusoid", "omega": omega, "ramp_periods": ramp_periods}
        },
    )


def source_run(
    physics: str,
    source: MultipoleSourceConfig,
    *,
    steps: int,
    mean_velocity: float = 0.0,
) -> dict[str, torch.Tensor]:
    """
    *source* stepped *steps* steps from a uniform fluid moving at *mean_velocity* along
    x.

    The recorded fields, indexed ``(batch, channel, time, x, y)``.
    """
    case, overrides = PHYSICS[physics]
    run_cfg = compose_case(
        case,
        [
            f"case.discretization.spatial.grid=[{GRID},{GRID}]",
            f"case.discretization.temporal.grid={steps}",
            *overrides,
        ],
    )
    set_multipole_sources(run_cfg, [source])
    solver, _ = build_solver(run_cfg)
    velocity = torch.zeros(1, 2, GRID, GRID, dtype=torch.float64)
    velocity[:, 0] = mean_velocity
    uniform = {
        "density": torch.ones(1, 1, GRID, GRID, dtype=torch.float64),
        "velocity": velocity,
        "temperature": torch.full((1, 1, GRID, GRID), 1.0 / 3.0, dtype=torch.float64),
    }
    return rollout_from_observables(solver, uniform, steps=steps)


def harmonic_coefficients(
    series: np.ndarray, omega: float, *, periods: float = 1.0
) -> tuple[float, float]:
    """
    ``(a, b)`` with ``series ~ a sin(w t) + b cos(w t)`` over the last *periods*.

    The two-parameter fit's normal equations, solved in closed form: over a window of a
    period or more the basis is nearly orthogonal and the determinant is far from zero.
    """
    end = series.shape[0]
    start = int(end - periods * 2.0 * np.pi / omega)
    t = np.arange(start, end, dtype=np.float64)
    sine, cosine, y = np.sin(omega * t), np.cos(omega * t), series[start:end]
    ss, cc, sc = sine @ sine, cosine @ cosine, sine @ cosine
    ys, yc = y @ sine, y @ cosine
    determinant = ss * cc - sc * sc
    return float((ys * cc - yc * sc) / determinant), float(
        (yc * ss - ys * sc) / determinant
    )


@dataclass(frozen=True)
class ForcedStep:
    """One collision step of the entropic weakly compressible physics, taken apart: the
    collision delivers the sources on the grid."""

    before: torch.Tensor
    """The populations ``f`` entering the collision."""
    unforced: torch.Tensor
    """``f + omega (Feq0 - f)``: the collision's rate toward the equilibrium of ``f``'s own moments."""
    after: torch.Tensor
    """After the collision and the sources: the step's result."""
    weights: torch.Tensor
    lattice: Lattice

    @property
    def delivered(self) -> torch.Tensor:
        """What the step added beyond the unforced relaxation: ``f'' - g0``."""
        return self.after - self.unforced


def forced_step(
    *,
    state_equilibrium: bool,
    nonequilibrium: float,
    source: float,
    seed: int = 0,
    grid: int = 8,
) -> ForcedStep:
    """
    A forced entropic step from random populations *nonequilibrium* away from
    equilibrium.

    The sources ``q`` and ``F`` are random of size *source*. With ``state_equilibrium`` the
    collision is given the equilibrium of the populations' own moments for its stabilizer
    model; without, the stabilizer sees the one the collision relaxes toward.
    """
    run_cfg = compose_case(
        "testing/minimal_weakly", [f"case.discretization.spatial.grid=[{grid},{grid}]"]
    )
    set_multipole_sources(
        run_cfg,
        [
            MultipoleSourceConfig(
                type="dipole",
                position=[grid // 2 + 0.5, grid // 2 + 0.5],  # the middle of the cell
                amplitude=1e-3,
                width=1.0,
                direction=[1.0, 0.0],
            )
        ],
    )
    solver, _ = build_solver(run_cfg)
    solver = kinetic_solver_of(solver)
    assert isinstance(solver, LBMSolver)
    physics, collision = solver.physics, solver.collision
    stabilizer = None if collision is None else collision.stabilizer
    assert physics is not None and collision is not None and stabilizer is not None
    if not state_equilibrium:
        object.__setattr__(solver, "populations_equilibrium", lambda fields: None)
    generator = torch.Generator().manual_seed(seed)
    dtype = torch.float64
    shape = (1, 1, grid, grid)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = solver.make_fields(
            observables={
                "density": 1.0
                + 0.02 * torch.randn(shape, generator=generator, dtype=dtype),
                "velocity": 0.03
                * torch.randn((1, 2, grid, grid), generator=generator, dtype=dtype),
                "temperature": torch.full(shape, 1.0 / 3.0, dtype=dtype),
            },
            units="lattice",
        )
        fields = solver.seed_populations_from_observables(fields, settle=False)
        populations = fields.dists["F"]
        fields.dists["F"] = populations * (
            1.0
            + nonequilibrium
            * (
                2.0 * torch.rand(populations.shape, generator=generator, dtype=dtype)
                - 1.0
            )
        )
        mass = source * torch.randn(shape, generator=generator, dtype=dtype)
        force = source * torch.randn(
            (1, 2, grid, grid), generator=generator, dtype=dtype
        )
        fields.forcing["q"] = mass
        fields.forcing["F_src"] = force
        physics.finalize_step_observables(fields)
        fields = solver.compute_equilibrium_populations(fields)
        before = fields.dists["F"].clone()
        solver.collide(fields)
        if not state_equilibrium:
            object.__delattr__(solver, "populations_equilibrium")
        unforced_equilibrium = solver.populations_equilibrium(fields)
        assert unforced_equilibrium is not None
        omega = 1.0 / collision.time_scale(fields)
        unforced = before + omega * (unforced_equilibrium - before)
        after = fields.dists["F_collided"].clone()
        weights = solver.lattice.weights(fields.observables["temperature"])
    return ForcedStep(before, unforced, after, weights, solver.lattice)
