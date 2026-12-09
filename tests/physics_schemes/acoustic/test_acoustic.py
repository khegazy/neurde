# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/physics_schemes/acoustic`: the recorded pressure is the fluctuation about the
ambient state, taken on the source-corrected density.

``p' = c0^2 (rho - rho0)`` [@Xiao2025, Eq. 22] on the density ``rho = sum f + q/2``
[@Xiao2025, Eq. 17]; an undisturbed field records ~0, not ``c0^2 rho0``.
"""

from __future__ import annotations

import pytest
import torch
from neurde.config.physics.acoustic import AcousticParameters
from neurde.fields import Fields
from neurde.physics_schemes.common.capabilities import StatedByPressure
from neurde.physics_schemes.common.multipole import (
    has_multipole_sources,
    quadrupole_force,
    write_multipole_sources,
)
from neurde.solver.lbm.physics.acoustic import LBMAcoustic
from pydantic import ValidationError
from tests.support.cases import compose_case
from tests.support.physics import finalize_observables, lattice, physics_for
from tests.support.solvers import (
    build_solver,
    fresh_solver_for,
    rollout_from_case_initialize,
    rollout_from_observables,
)

RHO0 = 1.0


@pytest.fixture(scope="module")
def acoustic() -> LBMAcoustic:
    velocity_set = lattice("D2Q9")
    return physics_for(
        LBMAcoustic,
        {
            "kinematic_viscosity": 0.1 / 3.0,
            "reference": {"density": RHO0},
        },
        velocity_set=velocity_set,
    )


def test_acoustic_pressure_is_xiao_eq22_fluctuation(acoustic: LBMAcoustic) -> None:
    rho0 = RHO0
    physics = acoustic
    c0 = physics.physics_parameters.fluid_sound_speed

    rest = physics.get_pressure(
        {"density": rho0 * torch.ones(1, 1, 4, 4, dtype=torch.float64)}
    )
    rho = rho0 + 1e-4 * torch.randn(1, 1, 4, 4, dtype=torch.float64)

    assert torch.equal(rest, torch.zeros_like(rest))
    torch.testing.assert_close(
        physics.get_pressure({"density": rho}), c0**2 * (rho - rho0)
    )


def test_acoustic_finalize_observables_uses_source_corrected_density(
    acoustic: LBMAcoustic,
) -> None:
    """
    The fluctuation operates on the source-corrected density.

    The density is [@Xiao2025, Eq. 17]. A rest state whose populations sum to rho0
    exactly records a bit-level zero.
    """
    physics = acoustic
    reference = physics.physics_parameters.reference
    populations = torch.zeros(1, 9, 4, 4, dtype=torch.float64)
    populations[:, 0] = reference.density
    q = 1e-3 * torch.ones(1, 1, 4, 4, dtype=torch.float64)

    sourced = finalize_observables(physics, {"F": populations}, forcing={"q": q})
    quiet = finalize_observables(physics, {"F": populations})

    expected_density = populations.sum(dim=1, keepdim=True) + 0.5 * q
    torch.testing.assert_close(sourced["density"], expected_density)
    torch.testing.assert_close(
        sourced["pressure"],
        physics.physics_parameters.fluid_sound_speed**2
        * (expected_density - reference.density),
    )
    assert torch.equal(quiet["pressure"], torch.zeros_like(quiet["pressure"]))


def test_acoustic_velocity_obeys_xiao_eqs_16_and_18(
    acoustic: LBMAcoustic,
) -> None:
    """
    ``u = (sum f c + F/2) / sum f`` and ``rho u = sum f c + (q u + F)/2``.

    The density is deliberately not ``rho0``: dividing the momentum by the reference
    density, as the physics once did, is wrong by ``rho / rho0``.
    """
    physics = acoustic
    velocity_set = lattice("D2Q9")
    c = velocity_set.velocities.to(torch.float64)
    generator = torch.Generator().manual_seed(3)
    populations = 0.12 + 0.02 * torch.rand(
        1, 9, 4, 4, generator=generator, dtype=torch.float64
    )
    q = 1e-2 * torch.randn(1, 1, 4, 4, generator=generator, dtype=torch.float64)
    force = 1e-2 * torch.randn(1, 2, 4, 4, generator=generator, dtype=torch.float64)

    observables = finalize_observables(
        physics, {"F": populations}, forcing={"q": q, "F_src": force}
    )

    population_density = populations.sum(dim=1, keepdim=True)
    momentum = torch.einsum("bq...,qd->bd...", populations, c)
    assert (population_density - RHO0).abs().min() > 0.05
    torch.testing.assert_close(
        observables["velocity"], (momentum + 0.5 * force) / population_density
    )
    torch.testing.assert_close(
        observables["density"] * observables["velocity"],
        momentum + 0.5 * (q * observables["velocity"] + force),
    )


def test_acoustic_records_the_momentum_its_populations_carry_with_the_force_half_step(
    acoustic: LBMAcoustic,
) -> None:
    """
    ``momentum = sum f c + F/2``: the numerator of [@Xiao2025, Eq. 18].

    Without a force the momentum is the bare ``sum f c``.
    """
    c = lattice("D2Q9").velocities.to(torch.float64)
    generator = torch.Generator().manual_seed(5)
    populations = 0.12 + 0.02 * torch.rand(
        1, 9, 4, 4, generator=generator, dtype=torch.float64
    )
    force = 1e-2 * torch.randn(1, 2, 4, 4, generator=generator, dtype=torch.float64)
    bare = torch.einsum("bq...,qd->bd...", populations, c)

    forced = finalize_observables(
        acoustic, {"F": populations}, forcing={"F_src": force}
    )
    free = finalize_observables(acoustic, {"F": populations})

    torch.testing.assert_close(forced["momentum_density"], bare + 0.5 * force)
    torch.testing.assert_close(free["momentum_density"], bare)
    assert forced["momentum_density"].shape == forced["velocity"].shape


def test_the_populations_own_moments_leave_the_sources_out_and_the_fields_alone(
    acoustic: LBMAcoustic,
) -> None:
    """
    The closure of the moments alone is the state a stabilizer's equilibrium is of:

    the populations' ``sum f``, ``sum f c`` and ``sum f c / sum f``, whatever the sources
    wrote, and reading it writes nothing onto the carrier.
    """
    c = lattice("D2Q9").velocities.to(torch.float64)
    generator = torch.Generator().manual_seed(7)
    populations = 0.12 + 0.02 * torch.rand(
        1, 9, 4, 4, generator=generator, dtype=torch.float64
    )
    q = 1e-2 * torch.randn(1, 1, 4, 4, generator=generator, dtype=torch.float64)
    force = 1e-2 * torch.randn(1, 2, 4, 4, generator=generator, dtype=torch.float64)
    fields = Fields.build(
        catalog=None, dists={"F": populations}, forcing={"q": q, "F_src": force}
    )

    bare = acoustic.get_observables(acoustic.moments(fields.dists))
    density, momentum, velocity = (
        bare["density"],
        bare["momentum_density"],
        bare["velocity"],
    )

    bare_density = populations.sum(dim=1, keepdim=True)
    bare_momentum = torch.einsum("bq...,qd->bd...", populations, c)
    torch.testing.assert_close(density, bare_density)
    torch.testing.assert_close(momentum, bare_momentum)
    torch.testing.assert_close(velocity, bare_momentum / bare_density)
    assert sorted(fields.forcing) == ["F_src", "q"]
    assert not fields.observables


@pytest.mark.parametrize("shifts", [None, "[0.1,0.0]"], ids=["unshifted", "shifted"])
def test_a_source_free_periodic_acoustic_run_conserves_mass_and_momentum(
    shifts: str | None,
) -> None:
    """
    ``sum rho`` and ``sum rho u`` are constants of a periodic run without sources.

    With the populations' own moments as the observables (``u = sum f c / sum f``) the
    collision conserves both, to rounding, at an amplitude where ``rho'/rho0`` is not
    small; dividing the momentum by ``rho0`` instead loses momentum and then diverges.
    A shifted lattice must conserve them too: its equilibrium once summed to 0.97 rho.
    """
    n = 24
    overrides = [
        "~case.physics.forcing_term",
        f"case.discretization.spatial.grid=[{n},{n}]",
        *([] if shifts is None else [f"case.lattice.shifts={shifts}"]),
    ]
    solver = fresh_solver_for("testing/minimal", *overrides)
    x = torch.arange(n, dtype=torch.float64)
    xx, yy = torch.meshgrid(x, x, indexing="ij")
    bump = torch.exp(-((xx - n / 2) ** 2 + (yy - n / 2) ** 2) / 18.0)
    observables = {
        "density": (1.0 + 0.1 * bump)[None, None],
        "velocity": torch.stack([0.03 * bump, torch.zeros_like(bump)])[None],
        "temperature": torch.full((1, 1, n, n), 1.0 / 3.0, dtype=torch.float64),
    }

    results = rollout_from_observables(solver, observables, steps=40)

    density, velocity = results["density"], results["velocity"]
    mass = density.sum(dim=(-2, -1))
    momentum = (density * velocity).sum(dim=(-2, -1))
    torch.testing.assert_close(mass, mass[..., :1].expand_as(mass), rtol=1e-10, atol=0)
    torch.testing.assert_close(
        momentum, momentum[..., :1].expand_as(momentum), rtol=0, atol=1e-10
    )


def test_supercardioid_paper_parameters_stay_finite_over_a_short_rollout() -> None:
    """
    The Case 5 amplitudes [@Xiao2025] (Fx=0.044, Bx=0.01) do not blow up in 150 steps.

    The paper's two-source supercardioid, shrunk to 64 x 64 with its sources at the
    centre and an absorbing sponge on every edge; the density stays finite and bounded.
    """
    edges = [
        f"case.boundary_conditions.{axis}.{side}.{key}"
        for axis in ("x", "y")
        for side in ("low", "high")
        for key in ("type=neuman", "absorbing.width=8", "absorbing.sigma_max=0.3")
    ]
    run_cfg = compose_case(
        "acoustic/supercardioid",
        [
            "case.discretization.spatial.grid=[64,64]",
            "case.discretization.temporal.grid=150",
            "case.physics.forcing_term.sources.0.position={cell:[32,32]}",
            "case.physics.forcing_term.sources.1.position={cell:[32,32]}",
            "~case.boundary_conditions.Periodic",
            *edges,
        ],
    )
    solver, _ = build_solver(run_cfg)
    _, observables = rollout_from_case_initialize(
        solver, run_cfg, run_cfg.case.discretization, steps=150
    )

    density = observables["density"]
    assert bool(torch.isfinite(density).all())
    assert float(density.abs().max()) < 1.5


def test_acoustic_has_no_get_density(acoustic: LBMAcoustic) -> None:
    """Its pressure is a fluctuation about the ambient, so a pressure boundary has no
    ideal-gas density to ask for: the physics says so."""
    assert not isinstance(acoustic, StatedByPressure)


ACOUSTIC_REFERENCE = {"density": 1.0}


def test_an_acoustic_case_authors_its_viscosity_directly() -> None:
    """There is no Reynolds closure: a linearized problem has no flow speed to scale by."""
    with pytest.raises(ValidationError, match="reynolds"):
        AcousticParameters.model_validate(
            {
                "kinematic_viscosity": 0.1,
                "reynolds": 100.0,
                "reference": ACOUSTIC_REFERENCE,
            }
        )
    with pytest.raises(ValidationError, match="kinematic_viscosity"):
        AcousticParameters.model_validate({"reference": ACOUSTIC_REFERENCE})


@pytest.mark.parametrize("viscosity", [0.0, -0.1])
def test_an_acoustic_viscosity_is_positive(viscosity: float) -> None:
    with pytest.raises(ValidationError, match="greater than 0"):
        AcousticParameters.model_validate(
            {"kinematic_viscosity": viscosity, "reference": ACOUSTIC_REFERENCE}
        )


@pytest.mark.parametrize("D", [2, 3])
def test_a_model_is_sized_from_the_components_each_observable_declares(D: int) -> None:
    """The velocity is not the only vector: the momentum has a component per axis, and a
    surrogate sized from the case counts what the run will hold."""
    declared = {spec.name: spec.components for spec in LBMAcoustic.variables(D)}

    assert {name: declared[name] for name in LBMAcoustic.core_observables(D)} == {
        "density": 1,
        "momentum_density": D,
        "velocity": D,
        "pressure": 1,
        "temperature": 1,
    }


def test_the_physics_puts_the_laws_sources_on_the_grid_as_q_and_the_total_force(
    acoustic: LBMAcoustic,
) -> None:
    """``q`` as the law gave it, and ``F_src = F + G`` with ``G`` the quadrupole force
    of the ``(longitudinal, lateral)`` pair, on ``forcing`` and not on the
    observables."""
    generator = torch.Generator().manual_seed(11)
    shape = (1, 2, 4, 4)
    mass = torch.randn(1, 1, 4, 4, generator=generator, dtype=torch.float64)
    dipole = torch.randn(shape, generator=generator, dtype=torch.float64)
    flux = torch.randn(1, 2, 2, 4, 4, generator=generator, dtype=torch.float64)
    fields = Fields.build(catalog=None)

    def difference(field: torch.Tensor, axis: int) -> torch.Tensor:
        return torch.roll(field, -1, dims=axis + 2) - field

    write_multipole_sources(
        fields,
        {"mass": mass, "momentum": dipole, "momentum_flux": flux},
        derivative=difference,
    )

    quadrupole = quadrupole_force(flux[:, 0], flux[:, 1], derivative=difference)
    torch.testing.assert_close(fields.forcing["q"], mass)
    torch.testing.assert_close(fields.forcing["F_src"], dipole + quadrupole)
    assert not fields.observables
    assert has_multipole_sources(fields)
    assert not has_multipole_sources(Fields.build(catalog=None))


@pytest.mark.parametrize(
    ("sources", "message"),
    [
        pytest.param({"mass": 0, "momentum": 0}, "missing", id="no_flux"),
        pytest.param(
            {"mass": 0, "momentum": 0, "momentum_flux": 0, "energy": 0},
            "extras",
            id="a_source_the_physics_has_no_equation_for",
        ),
    ],
)
def test_the_physics_refuses_sources_it_has_no_equation_for(
    acoustic: LBMAcoustic,
    sources: dict[str, int],
    message: str,
) -> None:
    with pytest.raises((ValueError, NotImplementedError), match=message):
        write_multipole_sources(
            Fields.build(catalog=None),
            {name: torch.zeros(1) for name in sources},
            derivative=lambda field, axis: field,
        )


def test_a_stress_pair_of_the_wrong_shape_is_refused(
    acoustic: LBMAcoustic,
) -> None:
    with pytest.raises(ValueError, match="momentum_flux must have shape"):
        write_multipole_sources(
            Fields.build(catalog=None),
            {
                "mass": torch.zeros(1, 1, 4, 4),
                "momentum": torch.zeros(1, 2, 4, 4),
                "momentum_flux": torch.zeros(1, 3, 2, 4, 4),
            },
            derivative=lambda field, axis: field,
        )


def test_the_sources_half_steps_are_added_without_a_population(
    acoustic: LBMAcoustic,
) -> None:
    """The shared machinery knows the sources and nothing else: a carrier with no
    populations is enough, and a source that is absent adds nothing. The momentum is
    ``rho u`` of [@Xiao2025, Eq. 16], ``(sum f c + F/2) rho / sum f``."""
    generator = torch.Generator().manual_seed(13)
    density = 1.0 + 0.1 * torch.rand(
        1, 1, 4, 4, generator=generator, dtype=torch.float64
    )
    momentum = torch.randn(1, 2, 4, 4, generator=generator, dtype=torch.float64)
    q = 1e-2 * torch.randn(1, 1, 4, 4, generator=generator, dtype=torch.float64)
    force = torch.randn(1, 2, 4, 4, generator=generator, dtype=torch.float64)

    both = Fields.build(catalog=None, forcing={"q": q, "F_src": force})
    neither = Fields.build(catalog=None)

    moments = {"density": density, "momentum_density": momentum}
    half = acoustic.half_step_moments(both, moments)
    same = acoustic.half_step_moments(neither, moments)

    torch.testing.assert_close(half["density"], density + 0.5 * q)
    torch.testing.assert_close(
        half["momentum_density"],
        (momentum + 0.5 * force) * (density + 0.5 * q) / density,
    )
    assert same["density"] is density and same["momentum_density"] is momentum


def test_a_population_sum_gone_negative_gives_a_finite_velocity_with_a_mass_source(
    acoustic: LBMAcoustic,
) -> None:
    """
    A learned equilibrium can leave ``sum f`` negative.

    The velocity is then the floored division of [@Xiao2025, Eq. 18], large but finite
    as it always was, not the overflow of a division by the floor twice.
    """
    generator = torch.Generator().manual_seed(3)
    populations = -1.0 + 0.01 * torch.rand(
        1, 9, 4, 4, generator=generator, dtype=torch.float64
    )
    q = 1e-2 * torch.randn(1, 1, 4, 4, generator=generator, dtype=torch.float64)
    force = 1e-2 * torch.randn(1, 2, 4, 4, generator=generator, dtype=torch.float64)

    observables = finalize_observables(
        acoustic, {"F": populations}, forcing={"q": q, "F_src": force}
    )

    c = lattice("D2Q9").velocities.to(torch.float64)
    numerator = torch.einsum("bq...,qd->bd...", populations, c) + 0.5 * force
    floor = torch.finfo(torch.float64).tiny
    assert torch.isfinite(observables["velocity"]).all()
    torch.testing.assert_close(observables["velocity"], numerator / floor)


def test_the_acoustic_riemann_invariant_is_the_pressure_over_the_impedance() -> None:
    """The physics is linear about rest, so ``u +- Phi`` with ``Phi = p' / (rho_0 c_0)``
    are its characteristic variables exactly: zero at rest, the speed ``c_0``, and the
    density recovered. At ``rho_0 = 2`` the impedance is not 1."""
    physics = physics_for(
        LBMAcoustic,
        {"kinematic_viscosity": 0.1 / 3.0, "reference": {"density": 2.0}},
        velocity_set=lattice("D2Q9"),
    )
    sound_speed = physics.physics_parameters.fluid_sound_speed
    density = torch.tensor([1.9, 2.0, 2.2], dtype=torch.float64)

    invariant = physics.get_riemann_invariant(density)

    torch.testing.assert_close(
        invariant, physics.get_pressure({"density": density}) / (2.0 * sound_speed)
    )
    assert float(invariant[1]) == 0.0
    torch.testing.assert_close(
        physics.get_wave_speed(density),
        sound_speed * torch.ones(3, dtype=torch.float64),
    )
    torch.testing.assert_close(
        physics.get_mass_from_riemann_invariant(invariant), density
    )
