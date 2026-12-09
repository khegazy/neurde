# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`simulations/compressible_mhd/initialize.py`: the random plasma of authored regime
numbers.

The state is built from the numbers a case authors (the sonic and Alfvén Mach numbers,
the share of the field in the uniform part, the compressive share of the velocity, the
cross helicity), so each is checked on the state it makes: the rms speed and field, the
plasma beta they imply, a field with no divergence under the stencil the solver keeps,
the correlation of the velocity with the field, and the scaling to the lattice that
keeps the numbers.
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.fields import Fields
from neurde.initialization.context import InitializeContext
from neurde.physics_schemes.compressible_mhd.physics import CompressibleMhd
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base import BaseSolver
from simulations.compressible_mhd.initialize import (
    RandomTurbulenceIC,
    central_curl,
    fastest_wave,
    random_turbulence_state,
    smooth_noise,
)
from tests.support import vlbm_oracle
from tests.support.cases import compose_case, load_case_initialize
from tests.support.solvers import build_solver, rollout_from_observables

GAMMA = 5.0 / 3.0
GRID = (64, 64)
CASE = "compressible_mhd/random_turbulence"


def regime(
    *,
    sonic_mach: float = 0.5,
    alfven_mach: float = 1.5,
    mean_field: float = 0.5,
    compressive_fraction: float = 0.2,
    cross_helicity: float = 0.3,
    k_peak: float = 4.0,
) -> RandomTurbulenceIC:
    return RandomTurbulenceIC(
        cfl=0.1,
        sonic_mach=sonic_mach,
        alfven_mach=alfven_mach,
        mean_field=mean_field,
        compressive_fraction=compressive_fraction,
        cross_helicity=cross_helicity,
        density_rms=0.1,
        k_peak=k_peak,
    )


def rms(field: torch.Tensor) -> float:
    return float(torch.sqrt((field * field).sum(dim=0).mean()))


def test_the_fastest_wave_is_the_flow_plus_the_fast_magnetosonic_bound() -> None:
    """``rho = 2``, ``|u| = 1/2``, ``|B|^2 = 1/100``, ``p = 3/10``: ``c_s^2 = 1/4``,
    ``v_A^2 = 1/200``, so ``|u| + sqrt(c_s^2 + v_A^2)``."""
    ones = torch.ones(4, 4, dtype=torch.float64)
    density = 2.0 * ones
    velocity = torch.stack([0.3 * ones, 0.4 * ones])
    field = torch.stack([0.1 * ones, 0.0 * ones])

    fastest = fastest_wave(density, velocity, field, 0.3, GAMMA)

    assert float(fastest) == pytest.approx(0.5 + math.sqrt(0.25 + 0.005), rel=1e-14)


def test_the_state_has_the_authored_rms_speed_and_field() -> None:
    ic = regime(sonic_mach=0.4, alfven_mach=2.0)

    density, velocity, field, pressure = random_turbulence_state(
        GRID, ic, GAMMA, 1, central_curl
    )

    assert rms(velocity) == pytest.approx(0.4, rel=1e-12)
    assert rms(field) == pytest.approx(0.4 / 2.0, rel=1e-12)
    assert pressure == pytest.approx(1.0 / GAMMA)
    assert float(density.mean()) == pytest.approx(1.0, abs=0.05)
    assert float((density - 1.0).pow(2).mean().sqrt()) == pytest.approx(0.1, rel=1e-6)


def test_the_plasma_beta_follows_from_the_two_mach_numbers() -> None:
    """``beta = 2 p / |B|^2 = (2 / gamma) (M_A / M_s)^2``: two of the three are free."""
    ic = regime(sonic_mach=0.3, alfven_mach=1.2)

    _, _, field, pressure = random_turbulence_state(GRID, ic, GAMMA, 2, central_curl)

    beta = 2.0 * pressure / float((field * field).sum(dim=0).mean())
    assert beta == pytest.approx((2.0 / GAMMA) * (1.2 / 0.3) ** 2, rel=1e-12)


def test_the_field_has_no_divergence_under_the_central_difference_of_the_powell_source() -> (
    None
):
    _, _, field, _ = random_turbulence_state(GRID, regime(), GAMMA, 3, central_curl)

    divergence = 0.5 * (field[0].roll(-1, 0) - field[0].roll(1, 0)) + 0.5 * (
        field[1].roll(-1, 1) - field[1].roll(1, 1)
    )

    assert float(divergence.abs().max()) < 1e-14 * float(field.abs().max())


@pytest.mark.parametrize("share", [0.0, 0.5, 1.0])
def test_the_uniform_field_is_the_authored_share_of_the_field_energy(
    share: float,
) -> None:
    ic = regime(mean_field=share)

    _, _, field, _ = random_turbulence_state(GRID, ic, GAMMA, 4, central_curl)

    total = rms(field) ** 2
    assert float(field[0].mean()) ** 2 == pytest.approx(
        share * total, rel=1e-9, abs=1e-12
    )
    assert float(field[1].mean()) == pytest.approx(0.0, abs=1e-12)


def test_a_realization_is_its_seed() -> None:
    ic = regime()

    first = random_turbulence_state(GRID, ic, GAMMA, 5, central_curl)
    again = random_turbulence_state(GRID, ic, GAMMA, 5, central_curl)
    other = random_turbulence_state(GRID, ic, GAMMA, 6, central_curl)

    for a, b in zip(first[:3], again[:3], strict=True):
        torch.testing.assert_close(a, b, rtol=0.0, atol=0.0)
    assert float((first[1] - other[1]).abs().max()) > 1e-3


@pytest.mark.parametrize("helicity", [-0.8, 0.0, 0.8])
def test_the_solenoidal_velocity_is_correlated_with_the_field_as_authored(
    helicity: float,
) -> None:
    """
    With no mean field and no compressive part, ``<u .

    b> / (u_rms b_rms)`` is the
    cross helicity (to the scatter of a finite number of modes).
    """
    ic = regime(
        mean_field=0.0,
        compressive_fraction=0.0,
        cross_helicity=helicity,
        k_peak=10.0,
        sonic_mach=0.5,
        alfven_mach=0.5,
    )

    _, velocity, field, _ = random_turbulence_state(
        (128, 128), ic, GAMMA, 7, central_curl
    )

    correlation = float((velocity * field).sum(dim=0).mean()) / (
        rms(velocity) * rms(field)
    )
    assert correlation == pytest.approx(helicity, abs=0.1)


def compressive_share(velocity: torch.Tensor) -> float:
    """The share of the energy of a periodic 2-D field in its curl-free part, by the
    Helmholtz split with the wavenumbers of the central difference (``sin k``), which is
    the stencil the state is built with."""
    nx, ny = velocity.shape[1:]
    kx = torch.sin(2.0 * math.pi * torch.fft.fftfreq(nx, dtype=torch.float64))
    ky = torch.sin(2.0 * math.pi * torch.fft.fftfreq(ny, dtype=torch.float64))
    wave_x, wave_y = torch.meshgrid(kx, ky, indexing="ij")
    k_squared = (wave_x**2 + wave_y**2).clamp_min(1e-300)
    spectrum = torch.fft.fftn(velocity, dim=(1, 2))
    along = (wave_x * spectrum[0] + wave_y * spectrum[1]) / k_squared
    compressive = float((along.abs() ** 2 * k_squared).sum())
    return compressive / float((spectrum.abs() ** 2).sum())


@pytest.mark.parametrize("share", [0.1, 0.3])
def test_the_compressive_share_is_the_share_of_the_velocity_energy_in_its_curl_free_part(
    share: float,
) -> None:
    ic = regime(compressive_fraction=share, k_peak=10.0)

    _, velocity, _, _ = random_turbulence_state((128, 128), ic, GAMMA, 9, central_curl)

    assert compressive_share(velocity) == pytest.approx(share, abs=0.05)


def test_a_fully_compressive_velocity_has_no_curl() -> None:
    _, velocity, _, _ = random_turbulence_state(
        GRID, regime(compressive_fraction=1.0), GAMMA, 8, central_curl
    )

    curl = 0.5 * (velocity[1].roll(-1, 0) - velocity[1].roll(1, 0)) - 0.5 * (
        velocity[0].roll(-1, 1) - velocity[0].roll(1, 1)
    )

    assert float(curl.abs().max()) < 1e-12 * float(velocity.abs().max())


def test_the_case_scales_each_member_to_the_lattice_and_keeps_the_regime_numbers() -> (
    None
):
    """A batch holds one realization per member, each with its fastest wave at ``cfl``,
    and the ratios of speeds are the authored ones whatever the scale."""
    members = 3
    run_cfg = compose_case(
        CASE,
        (
            "case.discretization.spatial.grid=[32,32]",
            f"case.N_simulations={members}",
            "++case.initial_conditions.sonic_mach=0.6",
            "++case.initial_conditions.alfven_mach=2.0",
            "++case.initial_conditions.seed=11",
        ),
    )
    solver, _ = build_solver(run_cfg)
    solver = kinetic_solver_of(solver)

    fields = load_case_initialize(run_cfg)(
        solver, InitializeContext.from_run(run_cfg)
    ).fields

    obs = fields.observables
    assert obs["velocity"].shape[0] == members
    speeds = []
    for member in range(members):
        density, velocity = obs["density"][member, 0], obs["velocity"][member]
        field, pressure = obs["magnetic_field"][member], obs["pressure"][member, 0]
        assert float(
            fastest_wave(density, velocity, field, pressure, GAMMA)
        ) == pytest.approx(0.1, rel=1e-12)
        sound = math.sqrt(GAMMA * float(pressure[0, 0]))  # rho_0 = 1
        assert rms(velocity) / sound == pytest.approx(0.6, rel=1e-12)
        assert rms(velocity) / rms(field) == pytest.approx(2.0, rel=1e-12)
        speeds.append(velocity.clone())
    assert float((speeds[0] - speeds[1]).abs().max()) > 1e-6
    torch.testing.assert_close(
        obs["temperature"], obs["pressure"] / obs["density"], rtol=1e-14, atol=0.0
    )


def relative_lattice_divergence(field: torch.Tensor) -> float:
    """The rms of the divergence the lattice keeps over the rms of ``|B|``."""
    divergence = vlbm_oracle.lattice_divergence(field)
    return float(
        divergence.pow(2).mean().sqrt() / (field * field).sum(dim=0).mean().sqrt()
    )


def lattice_initial_fields(
    overrides: tuple[str, ...] = (),
) -> tuple[BaseSolver, Fields]:
    run_cfg = compose_case(
        CASE, ("case.discretization.spatial.grid=[48,48]", *overrides)
    )
    solver, _ = build_solver(run_cfg)
    solver = kinetic_solver_of(solver)
    fields = load_case_initialize(run_cfg)(
        solver, InitializeContext.from_run(run_cfg)
    ).fields
    return solver, fields


def test_the_field_of_a_lattice_case_has_no_divergence_in_the_stencil_the_lattice_keeps() -> (
    None
):
    """The nine-point divergence of the populations' first moment (written out in the
    oracle, not the physics' symbol) is zero to roundoff, and the central difference,
    which is what the field was built with, is not."""
    _, fields = lattice_initial_fields()
    field = fields.observables["magnetic_field"][0]

    kept = vlbm_oracle.lattice_divergence(field)
    central = vlbm_oracle.divergence(field)

    assert float(kept.abs().max()) < 1e-13 * float(field.abs().max())
    assert float(central.abs().max()) > 1e-2 * float(field.abs().max())


def test_a_finite_volume_field_has_no_divergence_in_the_central_difference() -> None:
    """The face-flux transport differences the cell centres: its field is the central
    curl, and the lattice stencil does not vanish on it."""
    run_cfg = compose_case(
        "testing/minimal_compressible_mhd_finite_volume",
        ("case.discretization.spatial.grid=[32,32]",),
    )
    solver, _ = build_solver(run_cfg)
    physics = CompressibleMhd.require(kinetic_solver_of(solver).physics, reader="test")
    potential = smooth_potential()

    field = physics.solenoidal_field(potential)

    assert float(vlbm_oracle.divergence(field).abs().max()) < 1e-14 * float(
        field.abs().max()
    )
    assert float(vlbm_oracle.lattice_divergence(field).abs().max()) > 1e-3 * float(
        field.abs().max()
    )


def smooth_potential() -> torch.Tensor:
    generator = torch.Generator().manual_seed(3)
    return smooth_noise(GRID, regime(), generator)


def test_a_solenoidal_field_is_made_from_a_two_dimensional_potential() -> None:
    solver, _ = lattice_initial_fields()
    physics = CompressibleMhd.require(kinetic_solver_of(solver).physics, reader="test")

    with pytest.raises(ValueError, match="two-dimensional potential"):
        physics.solenoidal_field(torch.zeros(4, 4, 4, dtype=torch.float64))


def test_a_lattice_run_keeps_the_field_made_for_it_free_of_divergence() -> None:
    """The same plasma with a field built with the central curl starts with a divergence
    in the lattice's stencil, 2 % of the field, and a hundred steps leave 0.7 % of it;
    the field built with the lattice's own divergence starts with none and stays an
    order of magnitude below (what it has after a step is the non-equilibrium part of
    the populations, which the first moment of the observables does not see)."""
    solver, fields = lattice_initial_fields(
        ("++case.physics.parameters.relaxation_excess=0.01",)
    )
    observables = {name: value.clone() for name, value in fields.observables.items()}
    own = observables["magnetic_field"][0]
    ic = regime(alfven_mach=1.0, compressive_fraction=0.1, cross_helicity=0.0)
    _, _, central, _ = random_turbulence_state((48, 48), ic, GAMMA, 3, central_curl)
    central = central * (rms(own) / rms(central))

    final = {}
    for name, field in (("own", own), ("central", central)):
        observables["magnetic_field"] = field.unsqueeze(0).clone()
        recorded = rollout_from_observables(
            solver, observables, steps=100, record_observables=["magnetic_field"]
        )
        final[name] = relative_lattice_divergence(recorded["magnetic_field"][0, :, -1])

    assert relative_lattice_divergence(central) > 1e-2
    assert final["central"] > 5e-3
    assert final["own"] < 0.1 * final["central"]


@pytest.mark.parametrize(
    "case",
    [
        "compressible_mhd/orszag_tang_sl",
        "compressible_mhd/orszag_tang_dugks",
    ],
)
def test_the_start_of_a_finite_volume_case_has_no_cleaning_scalar_and_its_internal_energy(
    case: str,
) -> None:
    """``psi`` starts at zero where the field has no divergence, and the internal energy
    is ``p / (gamma - 1)``: what the populations of the solver carry beside the
    state."""
    run_cfg = compose_case(case, ("case.discretization.spatial.grid=[16,16]",))
    solver, _ = build_solver(run_cfg)
    solver = kinetic_solver_of(solver)

    fields = load_case_initialize(run_cfg)(
        solver, InitializeContext.from_run(run_cfg)
    ).fields

    observables = fields.observables
    assert float(observables["psi"].abs().max()) == 0.0
    torch.testing.assert_close(
        observables["internal_energy"],
        observables["pressure"] / (GAMMA - 1.0),
        rtol=1e-14,
        atol=0.0,
    )
