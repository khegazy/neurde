# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`FiniteVolumeCollision` (`neurde/solver/finite_volume/collision/collision.py`): the collide of a finite-volume step
on the cell populations, built here from a `Kinetics` with no solver.

[@Kallikounis2022, Sec. III B]: the BGK trapezoid ([@Kallikounis2022, Eqs. 42-43]); the
Prandtl heat flux relaxes at ``tau_2 = tau / Pr`` [@Kallikounis2024]. The bar-plus half step the DUGKS face-flux scheme builds from
these is tested with it (`tests/solver/finite_volume/transport/dugks/test_bar_plus.py`).
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.constants import VACUUM_RELAXATION_CROSSINGS
from neurde.fields import Fields
from neurde.fields.variables.names import viscous_time_key
from neurde.kinetic.contracts import GradPopulationContract
from neurde.solver.finite_volume.collision.collision import Vacuum
from neurde.solver.finite_volume.physics.compressible_fluids import (
    prandtl_energy_flux_part,
    prandtl_heat_flux_part,
)
from tests.support.collision import (
    MU,
    collision_carrier,
    collision_kinetics,
    collision_noise,
    collision_observables,
    collision_of,
    collision_tau,
)

MASS_TIME_KEY = viscous_time_key("ft")
"""Where the collide of the finite-volume gas writes the viscous time of its mass
population."""


def at_rest(rho: torch.Tensor, T: torch.Tensor) -> dict[str, torch.Tensor]:
    """The observables of a gas at rest with density *rho* and temperature *T*."""
    return {
        "density": rho,
        "velocity": torch.zeros_like(rho).expand(-1, 2, *rho.shape[2:]),
        "temperature": T,
    }


def carrier_at_rest(
    rho: torch.Tensor, T: torch.Tensor, dists: dict[str, torch.Tensor]
) -> Fields:
    """A carrier of *dists* with the observables of a gas at rest."""
    return collision_carrier(rho, T, dists, velocity=at_rest(rho, T)["velocity"])


def test_tau_is_the_physics_viscous_time_for_a_constant_dynamic_viscosity() -> None:
    """
    ``tau = mu / p`` with ``mu`` constant.

    The relation is [@Kallikounis2024, Eq. 84]. It follows the pressure and so halves
    when the density doubles.
    """
    kinetics = collision_kinetics()
    rho, T = collision_observables(kinetics)
    fields = carrier_at_rest(rho, T, {})

    collision_of(kinetics).viscous_time(fields, 1.0)

    torch.testing.assert_close(
        fields.mesoscopic[MASS_TIME_KEY], collision_tau(rho, T), rtol=1e-13, atol=0.0
    )
    doubled = carrier_at_rest(2.0 * rho, T, {})
    collision_of(kinetics).viscous_time(doubled, 1.0)
    torch.testing.assert_close(
        doubled.mesoscopic[MASS_TIME_KEY],
        0.5 * fields.mesoscopic[MASS_TIME_KEY],
        rtol=1e-13,
        atol=0.0,
    )


def test_tau_is_floored_at_eps_dt_where_the_collision_is_stiffer() -> None:
    """The floor is relative to the step: a step long enough that ``eps dt`` is the
    median of the viscous times floors the stiffer half and leaves the rest."""
    kinetics = collision_kinetics()
    rho, T = collision_observables(kinetics)
    raw = collision_tau(rho, T)
    eps = kinetics.numeric.eps
    dt = float(raw.median()) / eps
    floor = eps * dt
    fields = carrier_at_rest(rho, T, {})

    collision_of(kinetics).viscous_time(fields, dt)

    stiff = raw < floor
    assert stiff.any()
    assert (~stiff).any()
    tau = fields.mesoscopic[MASS_TIME_KEY]
    assert torch.equal(tau[stiff], torch.full_like(tau[stiff], floor))
    torch.testing.assert_close(tau[~stiff], raw[~stiff], rtol=1e-13, atol=0.0)


def test_the_floor_follows_the_step_and_not_a_fixed_time() -> None:
    """The viscous time of a gas that is ``eps dt`` of one step is ``4 eps dt`` of a
    step four times shorter, so the same state is floored only by the longer one."""
    kinetics = collision_kinetics()
    rho, T = collision_observables(kinetics)
    raw = collision_tau(rho, T)
    eps = kinetics.numeric.eps
    long_step = float(raw.min()) / eps * 4.0
    short_step = long_step / 16.0

    long_fields = carrier_at_rest(rho, T, {})
    short_fields = carrier_at_rest(rho, T, {})
    collision_of(kinetics).viscous_time(long_fields, long_step)
    collision_of(kinetics).viscous_time(short_fields, short_step)

    assert float(long_fields.mesoscopic[MASS_TIME_KEY].min()) == eps * long_step
    torch.testing.assert_close(
        short_fields.mesoscopic[MASS_TIME_KEY], raw, rtol=1e-13, atol=0.0
    )


def test_there_is_no_heat_flux_at_unit_prandtl() -> None:
    kinetics = collision_kinetics(1.0)
    rho, T = collision_observables(kinetics)
    fields = carrier_at_rest(rho, T, {})
    collision = collision_of(kinetics)
    collision.viscous_time(fields, 1.0)

    assert kinetics.physics.heat_flux(fields, kinetics) is None


def test_the_heat_flux_is_the_excess_of_each_population_relaxing_at_tau_over_prandtl() -> (
    None
):
    prandtl = 0.71
    kinetics = collision_kinetics(prandtl)
    rho, T = collision_observables(kinetics)
    equilibria = kinetics.equilibrium_populations(at_rest(rho, T))
    dists = {
        label: eq + collision_noise(eq, 21 + i)
        for i, (label, eq) in enumerate(equilibria.items())
    }
    fields = carrier_at_rest(rho, T, dists)
    collision = collision_of(kinetics)
    collision.viscous_time(fields, 1.0)
    owner = kinetics.lattice_for(GradPopulationContract.F)
    weights = owner.static_weights

    heat = kinetics.physics.heat_flux(fields, kinetics)

    assert heat is not None
    assert set(heat.parts) == {"ft", "gt"}
    torch.testing.assert_close(
        heat.parts["ft"],
        prandtl_heat_flux_part(
            dists["ft"],
            owner.velocities,
            owner.reference_temperature,
            weights,
            about=at_rest(rho, T)["velocity"],
        ),
    )
    torch.testing.assert_close(
        heat.parts["gt"],
        prandtl_energy_flux_part(
            dists["gt"],
            owner.velocities,
            owner.reference_temperature,
            weights,
            about=at_rest(rho, T)["velocity"],
        ),
    )
    torch.testing.assert_close(
        heat.tau, fields.mesoscopic[MASS_TIME_KEY] / prandtl, rtol=1e-13, atol=0.0
    )


def test_an_equilibrium_carrier_collides_to_itself() -> None:
    """Nothing relaxes: the collided populations are the equilibrium, at any Prandtl (the
    equilibrium has no heat-flux part) and with the staged sources absent."""
    for prandtl in (1.0, 0.71):
        kinetics = collision_kinetics(prandtl)
        rho, T = collision_observables(kinetics)
        equilibria = kinetics.equilibrium_populations(at_rest(rho, T))
        fields = carrier_at_rest(rho, T, dict(equilibria))

        collided = collision_of(kinetics).collide_populations(
            fields, equilibria, torch.tensor(0.1, dtype=torch.float64), None, None
        )

        assert set(collided.populations) == set(equilibria)
        assert collided.sources is None or not collided.sources
        for label, eq in equilibria.items():
            torch.testing.assert_close(
                collided.populations[label], eq, rtol=0.0, atol=1e-12
            )


def test_a_unit_prandtl_carrier_relaxes_toward_equilibrium_by_the_trapezoid_factor() -> (
    None
):
    """
    With one relaxation time, ``collided = eq + (2 tau - dt) / (2 tau + dt) delta``.

    The formula is [@Kallikounis2022, Eqs. 42-43], with ``delta = tilde - eq``, per
    population.
    """
    kinetics = collision_kinetics(1.0)
    rho, T = collision_observables(kinetics)
    equilibria = kinetics.equilibrium_populations(at_rest(rho, T))
    delta = {
        label: collision_noise(eq, 5 + i)
        for i, (label, eq) in enumerate(equilibria.items())
    }
    fields = carrier_at_rest(
        rho, T, {label: equilibria[label] + delta[label] for label in delta}
    )
    dt = torch.tensor(0.15, dtype=torch.float64)

    collided = collision_of(kinetics).collide_populations(
        fields, equilibria, dt, None, None
    )

    tau = collision_tau(rho, T)
    a = (2.0 * tau - dt) / (2.0 * tau + dt)
    for label, eq in equilibria.items():
        torch.testing.assert_close(
            collided.populations[label], eq + a * delta[label], rtol=1e-12, atol=1e-14
        )
    torch.testing.assert_close(
        fields.mesoscopic[MASS_TIME_KEY], tau, rtol=1e-13, atol=0.0
    )


def test_the_heat_flux_part_relaxes_at_tau_2_and_the_rest_at_tau() -> None:
    """A carrier whose whole departure from equilibrium is its heat-flux part (a part is
    its own excess) relaxes by the trapezoid factors of ``tau_2 = tau / Pr``."""
    prandtl = 0.71
    kinetics = collision_kinetics(prandtl)
    collision = collision_of(kinetics)
    rho, T = collision_observables(kinetics)
    equilibria = kinetics.equilibrium_populations(at_rest(rho, T))
    owner = kinetics.lattice_for(GradPopulationContract.F)
    weights = owner.static_weights
    theta = owner.reference_temperature
    parts = {
        "ft": prandtl_heat_flux_part(
            equilibria["ft"] + collision_noise(equilibria["ft"], 31),
            owner.velocities,
            theta,
            weights,
            about=at_rest(rho, T)["velocity"],
        ),
        "gt": prandtl_energy_flux_part(
            equilibria["gt"] + collision_noise(equilibria["gt"], 32),
            owner.velocities,
            theta,
            weights,
            about=at_rest(rho, T)["velocity"],
        ),
    }
    fields = carrier_at_rest(
        rho, T, {label: equilibria[label] + parts[label] for label in parts}
    )
    dt = torch.tensor(0.15, dtype=torch.float64)

    collided = collision.collide_populations(fields, equilibria, dt, None, None)

    tau_2 = fields.mesoscopic[MASS_TIME_KEY] / prandtl
    a_2 = (2.0 * tau_2 - dt) / (2.0 * tau_2 + dt)
    for label, eq in equilibria.items():
        torch.testing.assert_close(
            collided.populations[label], eq + a_2 * parts[label], rtol=1e-10, atol=1e-12
        )


def test_the_sources_enter_the_collided_populations() -> None:
    """
    ``2 tau dt / (2 tau + dt) S`` enters the collided populations.

    The sources follow [@Kallikounis2022, Eqs. 42-43]. The collide hands the sources it
    added to a transport that needs them again.
    """
    kinetics = collision_kinetics(1.0)
    rho, T = collision_observables(kinetics)
    equilibria = kinetics.equilibrium_populations(at_rest(rho, T))
    dists = {
        label: eq + collision_noise(eq, 41 + i)
        for i, (label, eq) in enumerate(equilibria.items())
    }
    sf = collision_noise(equilibria["ft"], 51)
    sg = collision_noise(equilibria["gt"], 52)
    dt = torch.tensor(0.15, dtype=torch.float64)
    collision = collision_of(kinetics)

    free = collision.collide_populations(
        carrier_at_rest(rho, T, dict(dists)), equilibria, dt, None, None
    )
    driven = collision.collide_populations(
        carrier_at_rest(rho, T, dict(dists)), equilibria, dt, sf, sg
    )

    tau = collision_tau(rho, T)
    coeff = 2.0 * tau * dt / (2.0 * tau + dt)
    for label, source in (("ft", sf), ("gt", sg)):
        torch.testing.assert_close(
            driven.populations[label] - free.populations[label],
            coeff * source,
            rtol=1e-10,
            atol=1e-13,
        )
    assert driven.sources is not None
    assert set(driven.sources) == {"ft", "gt"}


# --------------------------------------------------------------------------- #
# The offset of the stored populations when the step changes
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(("prandtl", "driven"), [(1.0, True), (0.71, False)])
def test_populations_stored_at_another_step_collide_as_the_ones_stored_at_this_step(
    prandtl: float, driven: bool
) -> None:
    """A stored population is ``phi + (h / 2 t) (phi - phi^eq) - (dt / 2) S``, with ``h``
    the step that made it ([@Kallikounis2022, Eq. 39]) and the source part moved to this
    step by the staging of the forcing. The collide with the offset ``h`` equals the
    collide of the populations stored at ``dt``. The heat flux of ``Pr != 1`` has the
    offset of ``tau_2``. The test builds both stored states from one set of
    populations, so that nothing but the offset differs. A source that has a heat-flux
    part at ``Pr != 1`` is the documented exception
    (:meth:`~neurde.solver.finite_volume.collision.collision.FiniteVolumeCollision.rebase_populations`),
    so the case at ``Pr = 0.71`` has no source."""
    kinetics = collision_kinetics(prandtl)
    collision = collision_of(kinetics)
    rho, T = collision_observables(kinetics)
    equilibria = kinetics.equilibrium_populations(at_rest(rho, T))
    owner = kinetics.lattice_for(GradPopulationContract.F)
    deviation = {
        label: collision_noise(eq, 61 + i)
        for i, (label, eq) in enumerate(equilibria.items())
    }
    heat = {
        "ft": prandtl_heat_flux_part(
            equilibria["ft"] + deviation["ft"],
            owner.velocities,
            owner.reference_temperature,
            owner.static_weights,
            about=at_rest(rho, T)["velocity"],
        ),
        "gt": prandtl_energy_flux_part(
            equilibria["gt"] + deviation["gt"],
            owner.velocities,
            owner.reference_temperature,
            owner.static_weights,
            about=at_rest(rho, T)["velocity"],
        ),
    }
    sources = (
        {
            "ft": collision_noise(equilibria["ft"], 71),
            "gt": collision_noise(equilibria["gt"], 72),
        }
        if driven
        else {}
    )
    sf, sg = sources.get("ft"), sources.get("gt")
    tau = collision_tau(rho, T)
    tau_2 = tau / prandtl
    dt, before = 0.15, 0.09

    def stored(step: float) -> dict[str, torch.Tensor]:
        return {
            label: equilibria[label]
            + (1.0 + step / (2.0 * tau)) * (deviation[label] - heat[label])
            + (1.0 + step / (2.0 * tau_2)) * heat[label]
            - 0.5 * dt * sources.get(label, 0.0)
            for label in equilibria
        }

    step = torch.tensor(dt, dtype=torch.float64)
    moved = collision.collide_populations(
        carrier_at_rest(rho, T, stored(before)),
        equilibria,
        step,
        sf,
        sg,
        offset=torch.tensor(before, dtype=torch.float64),
    )
    direct = collision.collide_populations(
        carrier_at_rest(rho, T, stored(dt)), equilibria, step, sf, sg
    )

    for label in equilibria:
        torch.testing.assert_close(
            moved.populations[label], direct.populations[label], rtol=1e-11, atol=1e-13
        )
    assert (moved.heat is None) == (direct.heat is None)


# --------------------------------------------------------------------------- #
# The relaxation time in a vacuum (`finite_volume.vacuum_density`)
# --------------------------------------------------------------------------- #

REACH = math.sqrt(3.0 + math.sqrt(6.0))
"""The largest node of D2Q16 in units of ``sqrt(T)``: the root of ``x^4 - 6 x^2 + 3``."""
SPACING = 0.5
CROSSING = VACUUM_RELAXATION_CROSSINGS * SPACING / REACH
"""The crossing time at ``T = 1`` and ``u = 0``, written from the closed form."""
EPSILON = 1.0e-3
DENSE, VACUUM = 1.0, 1.0e-6


def vacuum_tau(
    density: torch.Tensor,
    *,
    temperature: float = 1.0,
    velocity: torch.Tensor | None = None,
    dt: float = 1.0,
) -> torch.Tensor:
    """``tau`` of a 2-D carrier at *density*, relaxing in a vacuum at ``EPSILON``."""
    kinetics = collision_kinetics()
    T = torch.full_like(density, temperature)
    if velocity is None:
        velocity = torch.zeros(
            (1, 2, *density.shape[2:]), dtype=density.dtype, device=density.device
        )
    fields = collision_carrier(density, T, {}, velocity=velocity)
    collision_of(kinetics, vacuum=Vacuum(EPSILON, SPACING)).viscous_time(fields, dt)
    return fields.mesoscopic[MASS_TIME_KEY]


def box_of_vacuum(shape: tuple[int, ...], low: int, high: int) -> torch.Tensor:
    """A dense field of *shape* with a vacuum on ``[low, high)`` along every axis."""
    density = torch.full((1, 1, *shape), DENSE, dtype=torch.float64)
    density[(slice(None), slice(None), *([slice(low, high)] * len(shape)))] = VACUUM
    return density


def test_a_vacuum_relaxes_in_at_most_the_crossing_time_of_its_fastest_node() -> None:
    """The cap is ``spacing / sqrt(3 + sqrt 6)`` in the interior of the
    vacuum, and ``mu / p`` is left where the gas is: the raw ``tau`` of a vacuum cell is
    ``mu / (rho T) = 1e5``, a collisionless gas the closure cannot hold."""
    density = box_of_vacuum((9, 9), 2, 7)

    tau = vacuum_tau(density)

    raw = collision_tau(density, torch.ones_like(density))
    interior = torch.zeros_like(density, dtype=torch.bool)
    interior[:, :, 3:6, 3:6] = True
    assert float(raw[interior].min()) > 1e3 * CROSSING
    torch.testing.assert_close(
        tau[interior], torch.full_like(tau[interior], CROSSING), rtol=1e-13, atol=0.0
    )
    torch.testing.assert_close(tau[~interior], raw[~interior], rtol=1e-13, atol=0.0)


def test_a_population_at_the_viscous_time_takes_the_vacuum_cap_with_it() -> None:
    """Every population the physics gives no time of its own relaxes at the cap of the
    vacuum, the one tensor `tau` wrote; a population of its own time (the magnetic
    field) takes no cap (`test_compressible_mhd`)."""
    density = box_of_vacuum((9, 9), 2, 7)
    kinetics = collision_kinetics()
    fields = collision_carrier(
        density,
        torch.ones_like(density),
        {},
        velocity=torch.zeros((1, 2, 9, 9), dtype=density.dtype),
    )
    collision = collision_of(kinetics, vacuum=Vacuum(EPSILON, SPACING))
    collision.viscous_time(fields, 1.0)

    taus = collision.population_taus(fields, 1.0)

    assert set(taus) == set(kinetics.populations.labels)
    for tau in taus.values():
        assert tau is fields.mesoscopic[MASS_TIME_KEY]
        assert float(tau[0, 0, 4, 4]) == pytest.approx(CROSSING, rel=1e-13)


def test_the_crossing_time_does_not_follow_the_cells_temperature_or_velocity() -> None:
    """The nodes are the lattice's own: a cell at ``T = 4`` and one moving at ``u`` reach
    as far as one at rest at ``T = 1``."""
    density = box_of_vacuum((7, 7), 1, 6)
    interior = (slice(None), slice(None), slice(2, 5), slice(2, 5))

    hot = vacuum_tau(density, temperature=4.0)
    velocity = torch.zeros((1, 2, 7, 7), dtype=torch.float64)
    velocity[:, 1] = 3.0
    moving = vacuum_tau(density, velocity=velocity)

    for tau in (hot, moving):
        torch.testing.assert_close(
            tau[interior],
            torch.full_like(tau[interior], CROSSING),
            rtol=1e-13,
            atol=0.0,
        )


def test_a_cell_that_relaxes_faster_than_the_crossing_time_keeps_its_own() -> None:
    """The cap is a ``min``: a hot vacuum with ``mu / p`` already below it is left
    alone."""
    density = box_of_vacuum((7, 7), 1, 6)
    interior = (slice(None), slice(None), slice(2, 5), slice(2, 5))

    tau = vacuum_tau(density, temperature=1.0e12)

    own = MU / (VACUUM * 1.0e12)
    assert own < SPACING / (REACH * math.sqrt(1.0e12))
    torch.testing.assert_close(
        tau[interior], torch.full_like(tau[interior], own), rtol=1e-13, atol=0.0
    )


def test_one_cell_below_the_density_between_dense_ones_is_not_a_vacuum() -> None:
    """An undershoot, not a region: the foot of Leblanc's expansion undershoots by one
    cell to 4e-7 and a cap there made the run no better and its density 2 % worse."""
    density = torch.full((1, 1, 7, 7), DENSE, dtype=torch.float64)
    density[:, :, 3, 3] = VACUUM

    tau = vacuum_tau(density)

    raw = collision_tau(density, torch.ones_like(density))
    torch.testing.assert_close(tau, raw, rtol=1e-13, atol=0.0)


def test_a_dense_cell_on_a_diagonal_keeps_the_cell_out_of_the_vacuum() -> None:
    """The neighbourhood is the ``3^D`` box, the diagonals too, not the axis cross."""
    density = box_of_vacuum((11, 11), 1, 10)
    density[:, :, 5, 5] = DENSE

    tau = vacuum_tau(density)

    raw = collision_tau(density, torch.ones_like(density))
    near = torch.zeros_like(density, dtype=torch.bool)
    near[:, :, 4:7, 4:7] = True
    torch.testing.assert_close(tau[near], raw[near], rtol=1e-13, atol=0.0)
    for cell in ((3, 3), (3, 7), (7, 3), (7, 7)):
        assert float(tau[0, 0][cell]) == pytest.approx(CROSSING, rel=1e-13)


def test_a_vacuum_at_the_edge_of_the_array_is_a_vacuum_to_its_edge() -> None:
    """A cell at the edge has the neighbours that exist: the outflow of a vacuum is capped."""
    density = torch.full((1, 1, 6, 6), VACUUM, dtype=torch.float64)

    tau = vacuum_tau(density)

    torch.testing.assert_close(
        tau, torch.full_like(tau, CROSSING), rtol=1e-13, atol=0.0
    )


@pytest.mark.parametrize("dim", (1, 2, 3))
def test_the_region_is_the_box_of_every_dimension(dim: int) -> None:
    """The cells of a block of vacuum whose whole box is in it: ``(n - 2)^D`` of ``n^D``."""
    density = box_of_vacuum((8,) * dim, 2, 7)

    region = Vacuum(EPSILON, SPACING).region(density)

    assert region.shape == density.shape
    assert int(region.sum()) == 3**dim
    inner = (slice(None), slice(None), *([slice(3, 6)] * dim))
    assert bool(region[inner].all())


def test_the_cap_does_not_depend_on_how_the_axes_are_laid_out() -> None:
    """
    Exchange the two axes, and the two velocity components with them: ``tau`` is the
    exchanged ``tau``.

    The speed of a cell is the largest over every node and component (a face strip may
    lay its normal out first or last), a cap from the first component alone would not
    survive it.
    """
    generator = torch.Generator().manual_seed(7)
    density = box_of_vacuum((9, 6), 1, 5) * (
        1.0 + 0.1 * torch.rand((1, 1, 9, 6), generator=generator, dtype=torch.float64)
    )
    velocity = torch.zeros((1, 2, 9, 6), dtype=torch.float64)
    velocity[:, 0] = 5.0
    velocity[:, 1] = 0.3

    direct = vacuum_tau(density, velocity=velocity)
    exchanged = vacuum_tau(
        density.transpose(2, 3).contiguous(),
        velocity=velocity.flip(1).transpose(2, 3).contiguous(),
    )

    assert float(direct.min()) < float(direct.max())
    torch.testing.assert_close(exchanged.transpose(2, 3), direct, rtol=1e-13, atol=0.0)


def test_the_cap_is_floored_at_eps_dt_like_the_rest() -> None:
    """The collision floor is applied after it: a step of ``1 / eps`` puts it at one."""
    density = box_of_vacuum((7, 7), 1, 6)
    dt = 1.0 / collision_kinetics().numeric.eps

    tau = vacuum_tau(density, dt=dt)

    assert float(tau.min()) == pytest.approx(1.0, rel=1e-15)
    assert float(tau.min()) > CROSSING
