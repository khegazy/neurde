# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`Kinetics` (`neurde/solver/finite_volume/populations/kinetics.py`): the lattice kinetics of a finite-volume
run's population model, built here from a physics and a lattice map with no solver."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, override

import pytest
import torch
from neurde.fields import Fields
from neurde.kinetic.contracts import GradPopulationContract
from neurde.kinetic.gauge import FixedGauge
from neurde.lattice import Lattice
from neurde.physics_schemes.base.pressure import PressureConvention
from neurde.solver.finite_volume.physics.compressible_fluids import (
    FiniteVolumeCompressibleFluids,
)
from neurde.solver.finite_volume.physics.weakly_compressible_isothermal_fluids import (
    FiniteVolumeWeaklyCompressibleIsothermalFluids,
)
from neurde.solver.finite_volume.populations.kinetics import (
    ForceShift,
    Kinetics,
    ResponseTurn,
)
from neurde.solver.finite_volume.populations.population_map import PopulationLatticeMap
from tests.support.contexts import patch_parameter
from tests.support.finite_volume import finite_volume_kinetics
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.physics import lattice, physics_for
from tests.support.solvers import fresh_solver_for
from torch import Tensor

GAS = {
    "prandtl": 0.71,
    "specific_heat_ratio": 1.4,
    "dynamic_viscosity": 0.1,
    "R_specific": 1.0,
}
SPATIAL = (3, 2)


def _kinetics(
    *,
    f_lattice: Lattice | None = None,
    g_lattice: Lattice | None = None,
    parameters: dict[str, float] | None = None,
    equilibria: Mapping[str, Callable[..., Any]] | None = None,
) -> Kinetics:
    f_lattice = f_lattice or lattice("D2Q16")
    g_lattice = g_lattice or f_lattice
    physics = physics_for(
        FiniteVolumeCompressibleFluids, parameters or GAS, velocity_set=f_lattice
    )
    return Kinetics(
        numeric=physics.numeric,
        physics=physics,
        lattice_map=PopulationLatticeMap.from_contracts(
            f_lattice,
            {GradPopulationContract.F: f_lattice, GradPopulationContract.G: g_lattice},
        ),
        gauge=FixedGauge(f_lattice.reference_temperature),
        equilibria={} if equilibria is None else equilibria,
    )


def _observables(kinetics: Kinetics) -> tuple[Tensor, Tensor, Tensor]:
    """A density, a velocity and a temperature field, ``(1, 1|D, *SPATIAL)``."""
    dtype = kinetics.numeric.dtype
    generator = torch.Generator().manual_seed(7)
    rho = 0.5 + torch.rand((1, 1, *SPATIAL), generator=generator, dtype=dtype)
    u = 0.3 * torch.randn((1, 2, *SPATIAL), generator=generator, dtype=dtype)
    T = 0.5 + torch.rand((1, 1, *SPATIAL), generator=generator, dtype=dtype)
    return rho, u, T


def test_the_staged_sources_enter_the_population_each_belongs_to() -> None:
    """The momentum source enters the mass population and the energy source the energy
    one; an absent source is left out."""
    kinetics = _kinetics()
    momentum, energy = torch.ones(2), 2.0 * torch.ones(2)

    both = kinetics.population_sources(momentum, energy)

    assert both == {"ft": momentum, "gt": energy}
    assert kinetics.population_sources(momentum, None) == {"ft": momentum}
    assert kinetics.population_sources(None, energy) == {"gt": energy}
    assert kinetics.population_sources(None, None) == {}


def test_the_frame_of_a_fixed_gauge_is_at_rest_at_the_reference_temperature() -> None:
    kinetics = _kinetics()
    _, u, T = _observables(kinetics)

    frame = kinetics.frame_of(u, T)

    assert torch.all(frame.velocity == 0.0)
    assert torch.all(
        frame.temperature
        == kinetics.lattice_for(GradPopulationContract.F).reference_temperature
    )


def test_population_velocities_are_the_nodes_of_each_labels_own_lattice() -> None:
    """``v = sqrt(T_0 / T_L) c`` per label, ``c`` and ``T_L`` those of the lattice the
    label's Grad contract is on (``f`` on D2Q16, ``g`` on D2Q9 here) and ``T_0`` the
    reference temperature of the gauge, whatever the velocity and the temperature."""
    f_lattice, g_lattice = lattice("D2Q16"), lattice("D2Q9")
    kinetics = _kinetics(f_lattice=f_lattice, g_lattice=g_lattice)
    _, u, T = _observables(kinetics)

    velocities = kinetics.population_velocities(u, T)

    f_label, g_label = kinetics.populations.labels
    assert set(velocities) == {f_label, g_label}
    for label, owner in ((f_label, f_lattice), (g_label, g_lattice)):
        nodes = owner.velocities.reshape(1, owner.Q, 2, 1, 1)
        scale = (f_lattice.reference_temperature / owner.reference_temperature) ** 0.5
        expected = (scale * nodes).expand(1, owner.Q, 2, *SPATIAL)
        assert velocities[label].shape == (1, owner.Q, 2, *SPATIAL)
        torch.testing.assert_close(velocities[label], expected, rtol=1e-14, atol=1e-14)


def test_populations_on_one_lattice_share_one_velocity_tensor() -> None:
    kinetics = _kinetics()
    _, u, T = _observables(kinetics)

    velocities = kinetics.population_velocities(u, T)
    f_label, g_label = kinetics.populations.labels

    assert velocities[f_label] is velocities[g_label]
    torch.testing.assert_close(
        velocities[f_label],
        kinetics.peculiar_velocities(u, T, contract=GradPopulationContract.F),
    )


@pytest.mark.parametrize(
    "g_lattice",
    [None, lattice("D2Q9", use_static_weights=True)],
    ids=("one-lattice", "g-on-D2Q9"),
)
def test_an_equilibrium_recovers_the_observables_it_was_made_at(
    g_lattice: Lattice | None,
) -> None:
    """
    The equilibria of paper Eqs.

    (10)-(11) in the frame ``(u, T)``, summed against the
    model's moments, are the observables they were made at, whatever lattice ``g`` is on.
    """
    kinetics = finite_volume_kinetics(g_lattice=g_lattice, parameters=GAS)
    rho, u, T = _observables(kinetics)
    dists = kinetics.equilibrium_populations(
        {"density": rho, "velocity": u, "temperature": T}
    )

    probe = kinetics.observable_probe(dists, velocity=u, temperature=T)
    carrier = Fields.ephemeral(
        dists=dists, observables={"velocity": u, "temperature": T}
    )
    kinetics.conserved_from_pops(carrier)

    for observables in (probe.observables, carrier.observables):
        for name, expected in (("density", rho), ("velocity", u), ("temperature", T)):
            torch.testing.assert_close(
                observables[name], expected, rtol=0.0, atol=1e-12
            )


def test_a_force_shift_moves_the_recovered_velocity_and_temperature() -> None:
    """``u += delta`` and ``T += delta^2 / (2 C_v) + e / (rho C_v)``: the staged source
    the transformed populations are short of."""
    kinetics = finite_volume_kinetics(parameters=GAS)
    rho, u, T = _observables(kinetics)
    dists = kinetics.equilibrium_populations(
        {"density": rho, "velocity": u, "temperature": T}
    )
    delta = 0.01 * torch.ones_like(u)
    energy = 0.02 * torch.ones_like(rho)
    plain = Fields.ephemeral(dists=dists, observables={"velocity": u, "temperature": T})
    shifted = Fields.ephemeral(
        dists=dists, observables={"velocity": u, "temperature": T}
    )

    kinetics.conserved_from_pops(plain)
    kinetics.conserved_from_pops(
        shifted, shift=ForceShift(velocity=delta, energy=energy)
    )

    torch.testing.assert_close(
        shifted.observables["velocity"],
        plain.observables["velocity"] + delta,
        rtol=0.0,
        atol=1e-14,
    )
    expected = (
        plain.observables["temperature"]
        + 0.5 * (delta**2).sum(dim=1, keepdim=True) / kinetics.Cv
        + energy / (plain.observables["density"] * kinetics.Cv)
    )
    torch.testing.assert_close(
        shifted.observables["temperature"], expected, rtol=0.0, atol=1e-13
    )


def test_a_staged_source_that_follows_the_velocity_is_taken_at_the_velocity_recovered() -> (
    None
):
    """With a response the recovered velocity is the one the half step is taken at,
    ``u = u~ + part (a_staged + K (u - u_staged))``, to roundoff and not to an iteration
    (a rotation: ``K = f [[0, 1], [-1, 0]]``)."""
    kinetics = finite_volume_kinetics(parameters=GAS)
    rho, u, T = _observables(kinetics)
    dists = kinetics.equilibrium_populations(
        {"density": rho, "velocity": u, "temperature": T}
    )
    part, rate = 0.4, 0.8
    response = rate * torch.tensor([[0.0, 1.0], [-1.0, 0.0]], dtype=u.dtype).reshape(
        1, 2, 2, 1, 1
    )
    staged = 0.03 * torch.ones_like(u)
    reference = 0.5 * u
    brought = (response * reference.unsqueeze(1)).sum(dim=2)
    plain = Fields.ephemeral(dists=dists, observables={"velocity": u, "temperature": T})
    turned = Fields.ephemeral(
        dists=dists, observables={"velocity": u, "temperature": T}
    )

    kinetics.conserved_from_pops(plain)
    kinetics.conserved_from_pops(
        turned,
        shift=ForceShift(
            velocity=part * staged,
            turn=ResponseTurn(response=response, increment=staged - brought, part=part),
        ),
    )

    recovered = turned.observables["velocity"]
    follow = (response * (recovered - reference).unsqueeze(1)).sum(dim=2)
    torch.testing.assert_close(
        recovered,
        plain.observables["velocity"] + part * (staged + follow),
        rtol=0.0,
        atol=1e-14,
    )
    assert (
        float((recovered - plain.observables["velocity"] - part * staged).abs().max())
        > 1e-4
    )


def test_a_model_with_no_energy_population_has_the_physics_temperature() -> None:
    """One population: the observables are the physics' closure of its moments, and the
    temperature is the physics' isothermal one at the density's shape, not recovered."""
    physics = physics_for(
        FiniteVolumeWeaklyCompressibleIsothermalFluids, {"reynolds": 100.0, "mach": 0.1}
    )
    owner = physics.lattice
    kinetics = Kinetics(
        numeric=physics.numeric,
        physics=physics,
        lattice_map=PopulationLatticeMap.single(owner),
        gauge=FixedGauge(owner.reference_temperature),
        equilibria={},
    )
    assert not kinetics.populations.has_energy
    weights = owner.static_weights.view(1, -1, 1, 1)
    populations = (1.0 + 0.1 * torch.arange(1, 5).view(1, 1, 2, 2)) * weights
    nodes = owner.velocities.view(1, *owner.velocities.shape, 1, 1).expand(
        1, -1, -1, 2, 2
    )
    label = kinetics.populations.labels[0]

    observables = kinetics.observables_from_populations({label: populations}, nodes)
    rho, u, T = (
        observables["density"],
        observables["velocity"],
        observables["temperature"],
    )

    torch.testing.assert_close(rho, populations.sum(dim=1, keepdim=True))
    expected_T = physics.constant_temperature(rho)
    assert T.shape == rho.shape
    assert torch.all(T == expected_T)
    assert torch.all(T == owner.reference_temperature)
    torch.testing.assert_close(
        u, (populations.unsqueeze(2) * nodes).sum(dim=1) / rho, rtol=1e-12, atol=1e-14
    )


def test_the_heat_capacity_follows_the_physics_when_its_parameters_change() -> None:
    """``Cv`` is read from the physics, not copied at construction: a parameter driven
    after the kinetics was built is the one a step then sees."""
    kinetics = _kinetics()
    before = kinetics.Cv
    assert before == pytest.approx(float(kinetics.thermodynamics.heat_capacity))
    assert before == pytest.approx(1.0 / 0.4)

    patch_parameter(kinetics.physics.context, ("specific_heat_ratio",), 5.0 / 3.0)

    assert kinetics.Cv == pytest.approx(1.5)
    assert kinetics.Cv != pytest.approx(before)


def test_the_unit_prandtl_flag_follows_the_parameters() -> None:
    assert not _kinetics().unit_prandtl
    assert _kinetics(parameters={**GAS, "prandtl": 1.0}).unit_prandtl


def test_the_pressure_is_the_physics_into_the_observables() -> None:
    kinetics = _kinetics()
    rho, _, T = _observables(kinetics)
    observables = {"density": rho, "temperature": T}

    kinetics.pressure(observables)

    torch.testing.assert_close(observables["pressure"], rho * T * 1.0)


def test_the_equilibria_are_each_populations_own_component_run_on_the_observables() -> (
    None
):
    """Each label's component is run on a carrier of the observables and its population's
    equilibrium key is what comes back, by label."""
    seen: list[tuple[str, Tensor, object]] = []

    def component(key: str) -> Callable[..., None]:
        def run(carrier: Fields, *, warm_start: object = None) -> None:
            seen.append((key, carrier.observables["density"], warm_start))
            carrier.dists[key] = carrier.observables["density"] * len(seen)

        return run

    kinetics = _kinetics(equilibria={"ft": component("feq"), "gt": component("geq")})
    rho, _, T = _observables(kinetics)

    made = kinetics.equilibrium_populations({"density": rho, "temperature": T})

    assert [key for key, _, _ in seen] == ["feq", "geq"]
    assert all(warm is None for _, _, warm in seen)
    assert set(made) == {"ft", "gt"}
    assert torch.equal(made["ft"], rho * 1)
    assert torch.equal(made["gt"], rho * 2)


def test_equilibria_with_no_component_are_refused_rather_than_made_up() -> None:
    kinetics = _kinetics()
    rho, _, T = _observables(kinetics)

    with pytest.raises(RuntimeError, match="requires equilibria$"):
        kinetics.equilibrium_populations({"density": rho, "temperature": T})


def test_a_population_with_no_component_is_named_when_refused() -> None:
    kinetics = _kinetics(equilibria={"gt": lambda carrier, *, warm_start=None: None})
    rho, _, T = _observables(kinetics)

    with pytest.raises(RuntimeError, match=r"requires equilibria\['ft'\]"):
        kinetics.equilibrium_populations({"density": rho, "temperature": T})


class DoubledFrameIsothermal(FiniteVolumeWeaklyCompressibleIsothermalFluids):
    """An isothermal fluid whose frame is at twice the lattice temperature: a physics that
    scales its nodes by something other than the constant it records."""

    @override
    def get_frame_temperature(self, observables: Mapping[str, Tensor]) -> Tensor:
        return 2.0 * observables["temperature"]


def test_a_model_with_no_energy_population_holds_its_frame_at_the_physics_frame_temperature() -> (
    None
):
    """The temperature the observables of a model with no energy population carry is what its
    physics names for the frame (the recorded constant by default), at the density's
    shape."""
    observables = {}
    for physics_cls in (
        FiniteVolumeWeaklyCompressibleIsothermalFluids,
        DoubledFrameIsothermal,
    ):
        physics = physics_for(physics_cls, {"reynolds": 100.0, "mach": 0.1})
        owner = physics.lattice
        kinetics = Kinetics(
            numeric=physics.numeric,
            physics=physics,
            lattice_map=PopulationLatticeMap.single(owner),
            gauge=FixedGauge(owner.reference_temperature),
            equilibria={},
        )
        weights = owner.static_weights.view(1, -1, 1, 1)
        populations = (1.0 + 0.1 * torch.arange(1, 5).view(1, 1, 2, 2)) * weights
        nodes = owner.velocities.view(1, *owner.velocities.shape, 1, 1).expand(
            1, -1, -1, 2, 2
        )
        observables[physics_cls] = kinetics.observables_from_populations(
            {kinetics.populations.labels[0]: populations}, nodes
        )

    plain = observables[FiniteVolumeWeaklyCompressibleIsothermalFluids]["temperature"]
    doubled = observables[DoubledFrameIsothermal]["temperature"]
    assert doubled.shape == plain.shape
    assert torch.all(doubled == 2.0 * plain)


class MassFrameIsothermal(FiniteVolumeWeaklyCompressibleIsothermalFluids):
    """An isothermal fluid whose frame temperature is half its mass, as ``g h / 2`` is
    half the depth of shallow water."""

    @override
    def get_frame_temperature(self, observables: Mapping[str, Tensor]) -> Tensor:
        return 0.5 * observables[self.populations.mass_observable]


def test_the_frame_temperature_of_a_porous_cell_is_that_of_the_fluid_in_it() -> None:
    """
    A cell of porosity ``eps`` carries ``eps`` times the mass of its fluid, so a frame
    temperature that depends on the mass is read at ``mass / eps``: the same temperature
    as the populations per unit of fluid volume give with no porosity, which is what a
    face holds.

    With porosity one, and with none, the mass is the fluid's.
    """
    physics = physics_for(MassFrameIsothermal, {"reynolds": 100.0, "mach": 0.1})
    owner = physics.lattice
    kinetics = Kinetics(
        numeric=physics.numeric,
        physics=physics,
        lattice_map=PopulationLatticeMap.single(owner),
        gauge=FixedGauge(owner.reference_temperature),
        equilibria={},
    )
    label = kinetics.populations.labels[0]
    weights = owner.static_weights.view(1, -1, 1, 1)
    fluid = (1.0 + 0.1 * torch.arange(1, 5).view(1, 1, 2, 2)) * weights
    porosity = torch.tensor([[0.9, 0.5], [0.7, 0.3]], dtype=fluid.dtype).view(
        1, 1, 2, 2
    )
    nodes = owner.velocities.view(1, *owner.velocities.shape, 1, 1).expand(
        1, -1, -1, 2, 2
    )

    in_fluid = kinetics.observables_from_populations({label: fluid}, nodes)
    carried = kinetics.observables_from_populations(
        {label: fluid * porosity}, nodes, porosity=porosity
    )
    unit = kinetics.observables_from_populations(
        {label: fluid}, nodes, porosity=porosity**0
    )

    mass = kinetics.populations.mass_observable
    torch.testing.assert_close(carried["temperature"], in_fluid["temperature"])
    torch.testing.assert_close(carried[mass], porosity * in_fluid[mass])
    torch.testing.assert_close(unit["temperature"], in_fluid["temperature"])
    torch.testing.assert_close(
        kinetics.get_frame_temperature({**in_fluid, "porosity": porosity}),
        0.5 * in_fluid[mass] / porosity,
    )


def test_the_gas_constant_is_the_ideal_gas_physics_and_a_physics_with_none_refuses() -> (
    None
):
    """``R`` is the physics' ``R_specific`` for the gas and for the isothermal fluid; a
    physics that is not an ideal gas has none to give."""
    gas = _kinetics(parameters={**GAS, "R_specific": 2.5})
    assert gas.gas_constant == 2.5

    physics = physics_for(
        FiniteVolumeWeaklyCompressibleIsothermalFluids, {"reynolds": 100.0, "mach": 0.1}
    )
    isothermal = Kinetics(
        numeric=physics.numeric,
        physics=physics,
        lattice_map=PopulationLatticeMap.single(physics.lattice),
        gauge=FixedGauge(physics.lattice.reference_temperature),
        equilibria={},
    )
    assert isothermal.gas_constant == 1.0

    mhd = finite_volume_solver(
        fresh_solver_for("testing/minimal_compressible_mhd_finite_volume")
    ).kinetics
    with pytest.raises(TypeError, match="has no gas constant"):
        mhd.gas_constant


class NoPressureIsothermal(FiniteVolumeWeaklyCompressibleIsothermalFluids):
    """An isothermal fluid that records no pressure (a depth, say, has none)."""

    pressure_convention = PressureConvention.NONE


def test_a_physics_that_records_no_pressure_gets_none_written() -> None:
    """``Kinetics.pressure`` writes what the physics records and asks nothing of one
    that records none."""
    recorded = {}
    for physics_cls in (
        FiniteVolumeWeaklyCompressibleIsothermalFluids,
        NoPressureIsothermal,
    ):
        physics = physics_for(physics_cls, {"reynolds": 100.0, "mach": 0.1})
        kinetics = Kinetics(
            numeric=physics.numeric,
            physics=physics,
            lattice_map=PopulationLatticeMap.single(physics.lattice),
            gauge=FixedGauge(physics.lattice.reference_temperature),
            equilibria={},
        )
        observables = {"density": 1.0 + torch.rand((1, 1, *SPATIAL)).double()}
        kinetics.pressure(observables)
        recorded[physics_cls] = observables

    assert "pressure" in recorded[FiniteVolumeWeaklyCompressibleIsothermalFluids]
    assert "pressure" not in recorded[NoPressureIsothermal]


def test_the_thermodynamics_are_the_gas_of_a_model_with_an_energy_population() -> None:
    """``C_v``, the Prandtl number and the specific heat ratio are the physics', and a
    model with no energy population has none to give."""
    gas = _kinetics(parameters={**GAS, "specific_heat_ratio": 1.67})
    assert float(gas.thermodynamics.specific_heat_ratio) == pytest.approx(1.67)
    assert float(gas.thermodynamics.prandtl) == pytest.approx(0.71)
    assert float(gas.thermodynamics.heat_capacity) == gas.Cv

    physics = physics_for(
        FiniteVolumeWeaklyCompressibleIsothermalFluids, {"reynolds": 100.0, "mach": 0.1}
    )
    isothermal = Kinetics(
        numeric=physics.numeric,
        physics=physics,
        lattice_map=PopulationLatticeMap.single(physics.lattice),
        gauge=FixedGauge(physics.lattice.reference_temperature),
        equilibria={},
    )
    with pytest.raises(TypeError, match="no gas thermodynamics"):
        isothermal.thermodynamics


def test_the_nodes_relative_to_the_fluid_are_the_link_minus_the_velocity() -> None:
    """``xi - u`` is ``c - u``: the nodes do not move with the fluid."""
    kinetics = _kinetics()
    owner = kinetics.lattice_for(GradPopulationContract.F)
    u = torch.zeros(1, 2, *SPATIAL, dtype=torch.float64)
    u[:, 0] = 0.4
    T = torch.full((1, 1, *SPATIAL), 0.7, dtype=torch.float64)

    relative = kinetics.relative_velocities(u, T)

    links = owner.velocities.to(relative).view(1, -1, 2, 1, 1)
    expected = links - u.unsqueeze(1)
    torch.testing.assert_close(relative, expected.expand_as(relative))


def test_a_state_stated_by_its_pressure_is_closed_by_the_physics() -> None:
    """``T = p / (R rho)`` for the gas; the one constant for the isothermal fluid,
    whatever the pressure; and a physics that cannot close it (compressible MHD)
    refuses."""
    rho = torch.full((1, 1, *SPATIAL), 2.0, dtype=torch.float64)
    p = torch.full_like(rho, 6.0)

    gas = _kinetics(parameters={**GAS, "R_specific": 2.0})
    torch.testing.assert_close(
        gas.get_temperature_from_pressure(p, rho), torch.full_like(rho, 1.5)
    )

    physics = physics_for(
        FiniteVolumeWeaklyCompressibleIsothermalFluids, {"reynolds": 100.0, "mach": 0.1}
    )
    isothermal = Kinetics(
        numeric=physics.numeric,
        physics=physics,
        lattice_map=PopulationLatticeMap.single(physics.lattice),
        gauge=FixedGauge(physics.lattice.reference_temperature),
        equilibria={},
    )
    for pressure in (p, 10.0 * p):
        torch.testing.assert_close(
            isothermal.get_temperature_from_pressure(pressure, rho),
            torch.full_like(rho, physics.lattice.reference_temperature),
        )

    mhd = finite_volume_solver(
        fresh_solver_for("testing/minimal_compressible_mhd_finite_volume")
    ).kinetics
    with pytest.raises(TypeError, match="cannot state a state by its pressure"):
        mhd.get_temperature_from_pressure(p, rho)
