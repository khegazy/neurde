# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Thermal wall conditions (`...walls.conditions.thermal`): at a halfway link the
adiabatic and isothermal walls are pure bounce-back on ``G``."""

from __future__ import annotations

import pytest
import torch
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.lbm.boundaries.boundary_ops import channel_weights
from neurde.solver.lbm.boundaries.mesoscopic_reconstruction import (
    link_flux_shares,
)
from neurde.solver.lbm.boundaries.walls.conditions.thermal import (
    AdiabaticWall,
    IsothermalWall,
    RobinWall,
)
from neurde.solver.lbm.boundaries.walls.links import (
    BoundaryLinkSet,
    extract_fluid_solid_links,
)
from neurde.solver.lbm.boundaries.walls.post_stream import (
    halfway_bounce_back_post_stream,
)
from tests.support.lbm import closed_box_solver
from tests.support.physics import lattice
from tests.support.solvers import (
    rollout_from_observables,
    rollout_populations_and_observables,
)


def _wall_links_and_populations() -> tuple[BoundaryLinkSet, torch.Tensor]:
    solid = torch.zeros(6, 6, dtype=torch.bool)
    solid[0, :] = True
    links = extract_fluid_solid_links(solid, lattice("D2Q9").integer_links)
    return links, torch.randn(1, 9, 6, 6, dtype=torch.float64)


def _per_unit_temperature_flux(scale: float = 1.0) -> torch.Tensor:
    """The ``(1, 1, 6, 6)`` field of what ``G`` receives per unit flux of
    temperature."""
    return torch.full((1, 1, 6, 6), scale, dtype=torch.float64)


def _adiabatic_wall(links: BoundaryLinkSet, wall_flux: float = 0.0) -> AdiabaticWall:
    weights = channel_weights(lattice("D2Q9"), None)[0]
    return AdiabaticWall(
        links=links,
        flux_share=link_flux_shares(links, weights),
        wall_flux=wall_flux,
    )


def test_adiabatic_zero_flux_wall_is_halfway_bounce_back() -> None:
    links, g = _wall_links_and_populations()

    out = _adiabatic_wall(links).apply(
        g.clone(), energy_per_temperature_flux=_per_unit_temperature_flux()
    )

    torch.testing.assert_close(out, halfway_bounce_back_post_stream(g.clone(), links))


def test_isothermal_wall_at_a_halfway_link_is_pure_bounce_back() -> None:
    links, g = _wall_links_and_populations()

    out = IsothermalWall(links=links).apply(g)

    assert torch.equal(out, halfway_bounce_back_post_stream(g, links))


def test_a_wall_node_receives_the_flux_of_one_face_element_split_over_its_links() -> (
    None
):
    """Li's increment is for one bounce-back event per face node; D2Q9 has three links
    at a flat wall, so the increment is shared out and a node gets ``F`` in all."""
    links, g = _wall_links_and_populations()
    flux = 0.25

    scale = _per_unit_temperature_flux(5.0)
    heated = _adiabatic_wall(links, wall_flux=flux).apply(
        g.clone(), energy_per_temperature_flux=scale
    )
    bounced = _adiabatic_wall(links).apply(g.clone(), energy_per_temperature_flux=scale)

    delivered = (heated - bounced).sum(dim=1)[0]
    expected = torch.zeros(6, 6, dtype=torch.float64)
    expected[1, :] = 5.0 * flux  # what G holds per unit flux of temperature, here 5
    expected[5, :] = (
        5.0 * flux
    )  # the wall is periodic: row 5 sits next to row 0 as well
    torch.testing.assert_close(delivered, expected)


@pytest.mark.parametrize("geometry", ["halfway", "bouzidi"])
def test_a_closed_box_gains_the_flux_its_wall_is_told_to_deliver(
    geometry: str,
) -> None:
    """Total energy of a closed box of walls grows by ``F`` of temperature per wall node and
    step, as ``2 rho C_v F`` in the populations (``G`` holds twice the energy density): not
    the ``3 F`` of adding the increment to each of the three D2Q9 links (measured on the
    real solver before the shares: 2.95 F per node, the corner nodes having two
    links), and not ``F`` itself, a flux of energy in the units of a temperature."""
    nx, ny, steps, flux = 24, 16, 30, 1e-4
    solver = closed_box_solver(
        nx,
        ny,
        top_thermal=f"thermal: adiabatic, wall_flux: {flux}",
        geometry=geometry,
    )
    observables = {
        "density": torch.ones(1, 1, nx, ny, dtype=torch.float64),
        "velocity": torch.zeros(1, 2, nx, ny, dtype=torch.float64),
        "temperature": torch.full((1, 1, nx, ny), 0.2, dtype=torch.float64),
    }

    populations, _ = rollout_populations_and_observables(
        solver, observables, steps=steps, equilibrium_start=True
    )

    energy = populations["G"][0, :, :, 1 : nx - 1, 1 : ny - 1].sum(dim=(0, 2, 3))
    cv = float(kinetic_solver_of(solver).physics.physics_parameters.Cv)
    per_node_and_step = float(energy[-1] - energy[0]) / (steps - 1) / (flux * (nx - 2))
    assert per_node_and_step == pytest.approx(2.0 * cv, rel=1e-2)  # density 1


@pytest.mark.parametrize("temperature", [0.3, 0.1], ids=["hotter", "colder"])
def test_a_reacting_wall_relaxes_the_fluid_towards_the_equilibrium_temperature(
    temperature: float,
) -> None:
    """Li's surface reaction is ``F = k_r (T_eq - T)``, the flux into the fluid: a wall
    next to fluid hotter than ``T_eq`` takes heat out of it."""
    links, g = _wall_links_and_populations()
    rate, t_eq = 0.5, 0.2
    wall = RobinWall(
        links=links,
        flux_share=link_flux_shares(links, channel_weights(lattice("D2Q9"), None)[0]),
        reaction_rate=rate,
        equilibrium_temperature=t_eq,
    )

    reacting = wall.apply(
        g.clone(),
        temperature=torch.full((1, 1, 6, 6), temperature, dtype=torch.float64),
        energy_per_temperature_flux=_per_unit_temperature_flux(),
    )
    bounced = _adiabatic_wall(links).apply(
        g.clone(), energy_per_temperature_flux=_per_unit_temperature_flux()
    )

    delivered = (reacting - bounced).sum(dim=1)[0]
    expected = torch.zeros(6, 6, dtype=torch.float64)
    expected[1, :] = expected[5, :] = rate * (t_eq - temperature)
    torch.testing.assert_close(delivered, expected)


def test_a_closed_box_with_a_reacting_wall_cools_at_the_rate_the_reaction_sets() -> (
    None
):
    """The mean temperature of a closed box falls by ``k_r (T_eq - T_link) / H`` per step
    (the energy a flux of temperature carries is ``rho C_v`` times it, and ``G`` holds
    twice that, so ``rho`` and ``C_v`` drop out of the temperature), with ``T_link`` the
    temperature next to the wall at the start of the step. Measured on the real
    solver the wall once read the observables computed from the post-stream
    populations, where the wall-adjacent nodes lack the populations that came from the
    solid (0.2535 against 0.2597), and delivered 0.86 of this; added to the energy
    populations without ``2 rho C_v`` it would deliver a fifth."""
    nx, ny, steps, rate, t_eq = 24, 16, 41, 2e-3, 0.2
    solver = closed_box_solver(
        nx,
        ny,
        top_thermal=(
            f"thermal: robin, reaction_rate: {rate}, equilibrium_temperature: {t_eq}"
        ),
    )
    observables = {
        "density": torch.ones(1, 1, nx, ny, dtype=torch.float64),
        "velocity": torch.zeros(1, 2, nx, ny, dtype=torch.float64),
        "temperature": torch.full((1, 1, nx, ny), 0.26, dtype=torch.float64),
    }

    temperature = rollout_from_observables(
        solver, observables, steps=steps, equilibrium_start=True
    )["temperature"][0, 0]

    mean = temperature[:, 1 : nx - 1, 1 : ny - 1].mean(dim=(1, 2))
    next_to_wall = temperature[:, 1 : nx - 1, ny - 2].mean(dim=1)
    height = ny - 2
    predicted = float((rate * (t_eq - next_to_wall[:-1]) / height).sum())
    assert float(mean[-1] - mean[0]) == pytest.approx(predicted, rel=1e-2)
