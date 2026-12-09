# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The wall of a magnetic population (`...walls.conditions.magnetic`) on a real MHD
solver: a conducting wall holds no flux back and an insulating one takes the field it
is given, checked against the diffusion of a field in a slab that has them (the slab's
modes decay at ``eta (pi / L)^2``), and the refusals of what has no wall."""

from __future__ import annotations

import math
import re

import pytest
import torch
from neurde.config.common.walls import WallConditionConfig
from neurde.physics_schemes.mhd.physics import MHD
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base import BaseSolver
from neurde.solver.lbm.boundaries.walls.conditions.magnetic import (
    MagneticWall,
)
from neurde.solver.lbm.boundaries.walls.links import (
    extract_fluid_solid_links,
)
from neurde.solver.lbm.boundaries.walls.manager import WallManager
from tests.support.ibm import varied_lattice_fields
from tests.support.lbm import lbm_solver
from tests.support.physics import lattice
from tests.support.solvers import fresh_solver_for, rollout_from_observables

NX, NY, SOLID = 6, 36, 4
WIDTH = NY - SOLID
"""A slab of ``WIDTH`` fluid rows between the walls the solid rows leave when the box is
periodic: the walls sit half a cell outside the first and last."""
STEPS = 400
DT = torch.float64
AMPLITUDE = 1e-3


def _wall(kind: str | None, **extra: object) -> str:
    wall = {
        "type": "solid_wall",
        "momentum": "stationary_noslip",
        "thermal": "none",
        **({"magnetic": kind} if kind is not None else {}),
        **extra,
    }
    return (
        f"++case.obstacles=[{{kind: Box, enforcement: link_wall, low: [0, 0], "
        f"high: [{NX - 1}, {SOLID - 1}], wall: {str(wall).replace(chr(39), '')}}}]"
    )


def _slab(kind: str | None, *overrides: str, **extra: object) -> BaseSolver:
    """A magnetic-diffusion solver with resistivity 0.1 (lattice units) and a solid slab
    across the box."""
    return fresh_solver_for(
        "mhd/orszag_tang_vortex",
        f"case.discretization.spatial.grid=[{NX},{NY}]",
        "case.physics.parameters.reynolds=1.2",
        _wall(kind, **extra),
        *overrides,
    )


def _depth() -> torch.Tensor:
    """``(1, 1, NX, NY)`` distance from the lower wall in units of the slab width."""
    y = torch.arange(NY, dtype=DT).view(1, 1, 1, NY).expand(1, 1, NX, NY)
    return (y - (SOLID - 0.5)) / WIDTH


def _fluid() -> torch.Tensor:
    return (torch.arange(NY).view(1, 1, 1, NY) >= SOLID).expand(1, 1, NX, NY)


def _field_history(
    solver: BaseSolver, profile: torch.Tensor, *, steps: int = STEPS
) -> torch.Tensor:
    """The ``x`` component of the magnetic field through *steps* steps from *profile*
    (zero in the solid), ``(steps, NX, NY)``, with the fluid at rest."""
    field = torch.cat([profile * _fluid(), torch.zeros_like(profile)], dim=1)
    observables = {
        "density": torch.ones(1, 1, NX, NY, dtype=DT),
        "velocity": torch.zeros(1, 2, NX, NY, dtype=DT),
        "magnetic_field": field,
    }
    out = rollout_from_observables(
        solver,
        observables,
        steps=steps,
        equilibrium_start=True,
        record_observables=["magnetic_field"],
    )
    return out["magnetic_field"][0, 0]


def _decay_rate(history: torch.Tensor, mode: torch.Tensor) -> float:
    """The rate the mode's amplitude falls at over the second three quarters."""
    amplitude = (history * mode[0, 0]).sum(dim=(1, 2)) / (mode[0, 0] ** 2).sum()
    start = amplitude.shape[0] // 4
    return float(
        -torch.log(amplitude[-1] / amplitude[start]) / (amplitude.shape[0] - 1 - start)
    )


def _theory(solver: BaseSolver) -> float:
    """``eta (pi / L)^2``, the rate of the slab's lowest mode."""
    physics = kinetic_solver_of(solver).physics
    assert isinstance(physics, MHD)
    return float(physics.resistivity) * (math.pi / WIDTH) ** 2


def test_an_insulating_wall_holds_the_field_at_zero_and_the_slab_decays_at_the_rate_of_its_mode() -> (
    None
):
    solver = _slab("insulating")
    mode = torch.sin(math.pi * _depth()) * _fluid()

    history = _field_history(solver, AMPLITUDE * mode)

    assert _decay_rate(history, mode) == pytest.approx(_theory(solver), rel=5e-3)
    wall_row = history[-1, :, SOLID]
    assert float(wall_row.abs().max()) < 0.06 * AMPLITUDE


def test_a_conducting_wall_lets_no_flux_through_and_the_slab_decays_at_the_rate_of_its_mode() -> (
    None
):
    solver = _slab("conducting")
    mode = torch.cos(math.pi * _depth()) * _fluid()

    history = _field_history(solver, AMPLITUDE * mode)

    assert _decay_rate(history, mode) == pytest.approx(_theory(solver), rel=5e-3)
    assert float(history[-1, :, SOLID].min()) > 0.5 * AMPLITUDE  # not held at zero


def test_a_conducting_wall_keeps_the_flux_an_insulating_one_lets_out() -> None:
    """The same field, positive everywhere: with no flux through the walls its total is
    what it was; through walls that hold it at zero it drains."""
    profile = AMPLITUDE * torch.sin(math.pi * _depth())
    kept = _field_history(_slab("conducting"), profile)
    drained = _field_history(_slab("insulating"), profile)

    total = lambda h: float((h * _fluid()[0, 0]).sum(dim=(1, 2))[-1])  # noqa: E731
    start = float((profile * _fluid()).sum())
    assert total(kept) == pytest.approx(start, rel=1e-9)
    assert total(drained) < 0.7 * start


def test_an_insulating_wall_in_an_applied_field_holds_the_applied_field() -> None:
    """The field outside is the field at the wall: a uniform one is a steady state when
    it is the wall's, and is drained toward zero when the wall is not told of it."""
    applied = 0.05
    uniform = torch.full((1, 1, NX, NY), applied, dtype=DT)
    told = _field_history(
        _slab("insulating", wall_field=[applied, 0.0]), uniform, steps=100
    )
    unaware = _field_history(_slab("insulating"), uniform, steps=100)

    fluid = _fluid()[0, 0]
    torch.testing.assert_close(
        told[-1][fluid],
        torch.full_like(told[-1][fluid], applied),
        rtol=1e-9,
        atol=1e-10,
    )
    assert float(unaware[-1][fluid].min()) < 0.9 * applied


def test_the_links_bounce_the_magnetic_population_back_or_back_reversed() -> None:
    """Link by link: what the fluid node sent into the solid comes back on the opposite
    channel, as it is or as ``2 w B - g``."""
    units = lattice("D2Q9").integer_links
    solid = torch.zeros(8, 8, dtype=torch.bool)
    solid[:, :2] = True
    links = extract_fluid_solid_links(solid, units)
    weights = lattice("D2Q9").static_weights.to(DT)
    wall_field = torch.tensor([0.3, -0.2], dtype=DT)
    generator = torch.Generator().manual_seed(3)
    g = torch.rand(1, 2, 9, 8, 8, generator=generator, dtype=DT)

    for kind in ("conducting", "insulating"):
        out = MagneticWall(links, kind, weights, wall_field).apply(g)
        for k in range(links.n_links):
            q, bar = int(links.direction[k]), int(links.opposite[k])
            fluid, solid_cell = int(links.fluid_flat[k]), int(links.solid_flat[k])
            sent = g.reshape(1, 2, 9, -1)[0, :, q, solid_cell]
            got = out.reshape(1, 2, 9, -1)[0, :, bar, fluid]
            want = sent if kind == "conducting" else 2 * weights[q] * wall_field - sent
            torch.testing.assert_close(got, want)
        untouched = torch.ones(8 * 8, dtype=torch.bool)
        untouched[links.fluid_flat] = False
        torch.testing.assert_close(
            out.reshape(1, 2, 9, -1)[..., untouched],
            g.reshape(1, 2, 9, -1)[..., untouched],
        )


def test_an_obstacle_in_an_mhd_run_must_say_what_its_wall_does_to_the_field() -> None:
    with pytest.raises(
        ValueError, match=re.escape("wall.magnetic: conducting | insulating")
    ):
        _slab(None)


def test_a_magnetic_wall_is_refused_where_there_is_no_magnetic_population() -> None:
    with pytest.raises(ValueError, match="magnetic population"):
        fresh_solver_for(
            "flow_around_objects/cylinder",
            "++case.obstacles.0.wall.magnetic=conducting",
        )


def test_what_a_magnetic_wall_is_not_defined_for_is_refused() -> None:
    with pytest.raises(ValueError, match="halfway"):
        WallConditionConfig(magnetic="conducting", geometry="bouzidi")
    with pytest.raises(ValueError, match="magnetic population"):
        WallConditionConfig(magnetic="conducting", reconstruction="grad")
    with pytest.raises(ValueError, match="insulating"):
        WallConditionConfig(magnetic="conducting", wall_field=[0.1, 0.0])


def test_a_continuum_ibm_obstacle_is_refused_in_a_run_with_a_magnetic_population() -> (
    None
):
    """MHD takes no body force, and a continuum obstacle has no magnetic wall: a
    ``solid_wall`` obstacle (``wall.magnetic``) is the one it can have."""
    with pytest.raises(NotImplementedError, match="momentum source"):
        fresh_solver_for(
            "mhd/orszag_tang_vortex",
            "case.discretization.spatial.grid=[16,16]",
            "++case.obstacles=[{kind: Cylinder, enforcement: continuum_ibm, "
            "control_id: body, center: [8.0, 8.0], radius: 3.0, "
            "ibm: {thermal: none, marker_spacing: 1.0}}]",
        )


def test_a_magnetic_obstacle_held_at_equilibrium_keeps_its_interior_at_the_equilibrium() -> (
    None
):
    """A solid with ``interior: fixed_equilibrium`` is reset each step, ``Gmag`` too."""
    solver = fresh_solver_for(
        "mhd/orszag_tang_vortex",
        "case.discretization.spatial.grid=[24,24]",
        "++case.obstacles=[{kind: Cylinder, enforcement: link_wall, center: [12, 12], "
        "radius: 4, wall: {type: solid_wall, momentum: stationary_noslip, "
        "thermal: none, magnetic: conducting, interior: fixed_equilibrium}}]",
    )
    solver = lbm_solver(solver)
    manager = solver.obstacles.walls
    assert isinstance(manager, WallManager)
    interior = manager.bound_obstacles[0].fixed_region
    assert interior is not None
    fields = varied_lattice_fields((24, 24), seed=1)
    fields.observables["magnetic_field"] = 0.1 * torch.rand(1, 2, 24, 24, dtype=DT)
    generator = torch.Generator().manual_seed(2)
    fields.dists["F"] = 0.1 + torch.rand(1, 9, 24, 24, generator=generator, dtype=DT)
    fields.dists["Gmag"] = 0.1 + torch.rand(
        1, 2, 9, 24, 24, generator=generator, dtype=DT
    )

    out = manager.apply_post_stream(solver, fields)

    mask = interior.mask
    for label in ("F", "Gmag"):
        reference = solver.equilibrium_at_observables(
            label, out.observables, fields=out, context="test"
        )
        torch.testing.assert_close(
            out.dists[label][..., mask], reference[..., mask], rtol=1e-9, atol=1e-11
        )
