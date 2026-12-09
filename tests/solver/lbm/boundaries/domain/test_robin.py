# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The domain-face Robin / adiabatic condition on ``G``
(`neurde.solver.lbm.boundaries.domain.robin`): Li's bounce-back with a flux increment,
applied on a real solver's own face."""

from __future__ import annotations

from typing import Any, NamedTuple

import pytest
import torch
from neurde.lattice.lattice import opposite_direction_indices
from neurde.solver.lbm.boundaries.boundary_ops import channel_weights
from neurde.solver.lbm.boundaries.domain.robin import Robin
from tests.support.assertions import RTOL, present
from tests.support.cases import SI_SCALED_CELL, SI_SCALED_STEP
from tests.support.contexts import CPU64
from tests.support.ibm import lattice_fields
from tests.support.lbm import domain_boundary, face_boundary_solver, lbm_solver
from tests.support.physics import lattice

GRID = (5, 4)
D2Q9 = lattice("D2Q9")
OPPOSITE = opposite_direction_indices(D2Q9.integer_links)
WEIGHTS = channel_weights(D2Q9, None)[0]
# The face is the high-x one: its outgoing channels have c_x > 0, its unknowns c_x < 0.
UNKNOWN = (D2Q9.integer_links[:, 0] < 0).nonzero().flatten().tolist()
KNOWN = (D2Q9.integer_links[:, 0] >= 0).nonzero().flatten().tolist()


class Faced(NamedTuple):
    """A Robin high-x face applied to populations of a fluid of density 1."""

    out: torch.Tensor
    """The ``G`` the face leaves."""
    G: torch.Tensor
    """The post-stream ``G`` it was given, ``(1, Q, *GRID)`` and random."""
    Gc: torch.Tensor
    """The post-collision ``G_collided`` it was given."""
    to_energy: float
    """What ``G`` receives per unit flux of temperature, ``2 rho C_v``."""


def _faced_populations(
    face_distance: float,
    wall_flux: float = 0.0,
    *,
    collided_temperature: float | None = None,
    variant: str | None = None,
    **params: Any,
) -> Faced:
    """
    The face on a fluid at rest of density 1 (``F_collided`` the rest populations);
    *params* are its own settings besides ``wall_flux``.

    ``G_collided`` is random, or the rest energy populations at *collided_temperature*
    when it is given: the temperature the face reads. *variant* is a unit variant of
    the tests: the populations are in lattice units whatever it is.
    """
    solver = face_boundary_solver(
        "robin",
        grid=GRID,
        face_distance=face_distance,
        wall_flux=wall_flux,
        variant=variant,
        **params,
    )
    generator = torch.Generator().manual_seed(11)
    G, Gc = (
        torch.randn(1, D2Q9.Q, *GRID, generator=generator, dtype=torch.float64)
        for _ in range(2)
    )
    cv = float(lbm_solver(solver).physics.physics_parameters.Cv)
    if collided_temperature is not None:
        Gc = (2.0 * cv * collided_temperature * WEIGHTS).view(1, -1, 1, 1).expand_as(Gc)
    Fc = WEIGHTS.view(1, -1, 1, 1).expand_as(Gc)
    fields = lattice_fields(
        GRID,
        velocity=[0.0, 0.0],
        dists={"G": G.clone(), "G_collided": Gc.clone(), "F_collided": Fc.clone()},
    )

    out = domain_boundary(solver)(lbm_solver(solver), fields).dists["G"]

    return Faced(out, G, Gc, 2.0 * cv)


def test_robin_rejects_reaction_without_equilibrium_temperature() -> None:
    with pytest.raises(ValueError, match="equilibrium_temperature"):
        Robin(
            N_spatial_dims=2,
            dimensions=[0],
            boundaries=[1],
            numeric=CPU64,
            reaction_rate=1.0,
        )


def test_robin_reads_the_post_collision_populations() -> None:
    solver = face_boundary_solver("robin", grid=GRID, face_distance=0.5)
    G = torch.randn(1, D2Q9.Q, *GRID, dtype=torch.float64)
    fields = lattice_fields(GRID, velocity=[0.0, 0.0], dists={"G": G})

    with pytest.raises(RuntimeError, match="G_collided"):
        domain_boundary(solver)(lbm_solver(solver), fields)


def test_robin_adiabatic_halfway_face_bounces_back_the_post_collision_population() -> (
    None
):
    """Zero flux at ``d = 1/2``: each unknown takes the opposite channel's post-
    collision value at the face node (after the stream, ``G`` there holds what arrived
    from the next node in); the rest of the grid is untouched."""
    out, G, Gc, _ = _faced_populations(0.5, 0.0)

    for u in UNKNOWN:
        torch.testing.assert_close(out[:, u, -1], Gc[:, int(OPPOSITE[u]), -1])
    torch.testing.assert_close(out[:, KNOWN, -1], G[:, KNOWN, -1])
    torch.testing.assert_close(out[:, :, :-1], G[:, :, :-1])


def test_robin_constant_flux_is_shared_out_over_the_unknown_channels() -> None:
    """The increment is one face element's flux: split in proportion to the lattice
    weights (``6 w`` on D2Q9) so the three unknown channels add up to it."""
    flux = 0.25
    heated, _, _, to_energy = _faced_populations(0.5, flux)
    bounced, *_ = _faced_populations(0.5, 0.0)

    for u in UNKNOWN:
        torch.testing.assert_close(
            (heated - bounced)[:, u, -1],
            torch.full_like(
                heated[:, u, -1], flux * to_energy * 6.0 * float(WEIGHTS[u])
            ),
        )
    delivered = (heated - bounced)[:, UNKNOWN, -1].sum(dim=1)
    torch.testing.assert_close(delivered, torch.full_like(delivered, flux * to_energy))


def test_robin_full_grid_face_follows_li_m_scheme_on_the_post_collision_populations() -> (
    None
):
    """
    ``d = 1`` (Li Eq.

    29): the node next to the face enters, from the post-collision array.
    """
    flux = 0.25
    d = 1.0
    out, _, Gc, to_energy = _faced_populations(d, flux)

    for u in UNKNOWN:
        partner = int(OPPOSITE[u])
        expected = (
            (d - 0.5) * Gc[:, u, -1]
            + (0.5 - d) * Gc[:, partner, -2]
            + (0.5 + d) * Gc[:, partner, -1]
            + flux * to_energy * 6.0 * float(WEIGHTS[u])
        ) / (d + 0.5)
        torch.testing.assert_close(out[:, u, -1], expected)


@pytest.mark.parametrize(
    ("temperature", "sign"), [(0.3, -1.0), (0.1, 1.0)], ids=["hotter", "colder"]
)
def test_a_reacting_face_relaxes_the_fluid_towards_the_equilibrium_temperature(
    temperature: float, sign: float
) -> None:
    """Li's surface reaction is ``F = k_r (T_eq - T)``, the flux of temperature into the
    fluid, with ``T`` the temperature of the post-collision populations (the observables
    at a face's turn lack the populations it is about to close): a face next to fluid
    hotter than ``T_eq`` takes heat out (the sign was once the opposite, which made the
    reaction feed the temperature it should relax)."""
    rate, t_eq = 0.5, 0.2
    reacting, _, _, to_energy = _faced_populations(
        0.5,
        reaction_rate=rate,
        equilibrium_temperature=t_eq,
        collided_temperature=temperature,
    )
    bounced, *_ = _faced_populations(0.5, collided_temperature=temperature)

    delivered = (reacting - bounced)[:, UNKNOWN, -1].sum(dim=1)
    expected = to_energy * rate * (t_eq - temperature)
    assert sign * expected > 0
    torch.testing.assert_close(delivered, torch.full_like(delivered, expected))


@pytest.mark.parametrize("case", ["testing/minimal_weakly", "testing/minimal"])
def test_a_robin_face_is_refused_on_a_physics_with_no_energy_population(
    case: str,
) -> None:
    """The face sets a heat flux and reaction on the energy population; without one it
    used to be built and silently do nothing."""
    with pytest.raises(ValueError, match="energy population"):
        face_boundary_solver(
            "robin", grid=GRID, case=case, face_distance=0.5, wall_flux=0.0
        )


def _delivered(faced: Faced, bounced: Faced) -> torch.Tensor:
    """The energy that the face adds to the unknown channels of one face node."""
    return (faced.out - bounced.out)[:, UNKNOWN, -1].sum(dim=1)


def test_a_face_in_a_scaled_system_takes_its_flux_in_the_case_units() -> None:
    """``F`` is a temperature times a speed: the face divides it by both factors."""
    flux = 3.0
    scaled = _faced_populations(0.5, flux, variant="SI_scaled")
    bounced = _faced_populations(0.5, 0.0, variant="SI_scaled")
    solver = face_boundary_solver(
        "robin", grid=GRID, variant="SI_scaled", wall_flux=flux
    )
    temperature = present(lbm_solver(solver).context.units["temperature"].factor)
    speed = SI_SCALED_CELL / SI_SCALED_STEP

    assert temperature != 1.0
    delivered = _delivered(scaled, bounced)
    expected = scaled.to_energy * flux / (temperature * speed)
    torch.testing.assert_close(
        delivered, torch.full_like(delivered, expected), rtol=RTOL, atol=0.0
    )


def test_a_reacting_face_in_a_scaled_system_takes_its_rate_and_temperature_in_the_case_units() -> (
    None
):
    """``k_r`` is a speed and ``T_eq`` a temperature, both in the case's units."""
    rate, t_eq, face_temperature = 0.2, 150.0, 0.1
    reacting = _faced_populations(
        0.5,
        reaction_rate=rate,
        equilibrium_temperature=t_eq,
        variant="SI_scaled",
        collided_temperature=face_temperature,
    )
    bounced = _faced_populations(
        0.5, variant="SI_scaled", collided_temperature=face_temperature
    )
    solver = face_boundary_solver(
        "robin",
        grid=GRID,
        variant="SI_scaled",
        reaction_rate=rate,
        equilibrium_temperature=t_eq,
    )
    temperature = present(lbm_solver(solver).context.units["temperature"].factor)
    speed = SI_SCALED_CELL / SI_SCALED_STEP

    delivered = _delivered(reacting, bounced)
    expected = (
        reacting.to_energy * (rate / speed) * (t_eq / temperature - face_temperature)
    )
    torch.testing.assert_close(
        delivered, torch.full_like(delivered, expected), rtol=RTOL, atol=0.0
    )


def test_a_face_in_lattice_units_keeps_the_numbers_it_states() -> None:
    flux = 0.25
    heated = _faced_populations(0.5, flux, variant="lattice")
    bounced = _faced_populations(0.5, 0.0, variant="lattice")

    delivered = _delivered(heated, bounced)
    torch.testing.assert_close(
        delivered, torch.full_like(delivered, flux * heated.to_energy)
    )
