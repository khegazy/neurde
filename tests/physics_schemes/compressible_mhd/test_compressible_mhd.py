# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/physics_schemes/compressible_mhd`: compressible ideal MHD by the vectorial
lattice Boltzmann method of [@Bukreev2026].

The populations carry the conserved variable in their zeroth moment and its physical flux
in their first, and the physics advects them with one relaxation time: the equilibria are
checked against the flux of ideal MHD written out here, a step against a plain-torch
oracle of the paper's physics, and the macroscopic waves against the linear theory (the
Alfvén wave at ``B_0 / sqrt(rho)``, the sound wave at ``sqrt(gamma p / rho)``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Literal

import pytest
import torch
from neurde.config.common.walls import WallConditionConfig
from neurde.config.tagged_unions import validate_physics_config
from neurde.fields import Fields
from neurde.fields.variables.names import viscous_time_key
from neurde.initialization.context import InitializeContext
from neurde.initialization.loader import stage_boundary
from neurde.kinetic.contracts import GradPopulationContract
from neurde.obstacles.geometry import Box
from neurde.physics_schemes.compressible_mhd.parameters import (
    CompressibleMhdPhysicsParameters,
)
from neurde.physics_schemes.compressible_mhd.physics import CompressibleMhd
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.finite_volume.collision.relaxation import (
    collide_coefficients,
    recovery_coefficients,
)
from neurde.solver.finite_volume.forcing.context import ForceBuildContext
from neurde.solver.finite_volume.forcing.staged import StagedForce
from neurde.solver.finite_volume.forcing.staging import build_population_pack
from neurde.solver.finite_volume.solver import FiniteVolumeSolver
from neurde.solver.finite_volume.transport.dugks.bar_plus import bar_plus_from_tilde
from neurde.solver.finite_volume.transport.dugks.face_pass.finalize import (
    recover_raw_average_frame,
)
from neurde.solver.finite_volume.transport.dugks.split_flux import (
    SplitSide,
    split_face_flux,
)
from neurde.solver.lbm.physics.base import LBMPhysics
from neurde.units.relaxation import step_rate
from tests.support import vlbm_oracle
from tests.support.assertions import narrow
from tests.support.cases import apply_periodic_box, compose_case
from tests.support.contexts import CPU64
from tests.support.finite_volume_solver import (
    face_staged_force,
    finite_volume_solver,
    invoke_step,
    prepare_trial_dt,
)
from tests.support.obstacles import case_obstacles
from tests.support.solvers import (
    build_solver,
    fresh_solver_for,
    rollout_from_observables,
    solver_default_dtype,
    solver_for,
    solver_units,
    surrogate_for,
)

CASE = "testing/minimal_compressible_mhd"
FINITE_VOLUME_CASE = "testing/minimal_compressible_mhd_finite_volume"
SL_CASE = "testing/minimal_compressible_mhd_sl"
GAMMA = 5.0 / 3.0
EXCESS = 0.0034
"""``relaxation_excess`` of the case (`configs/physics/compressible_mhd.yaml`)."""


def smooth_state(n: int) -> dict[str, torch.Tensor]:
    """A smooth periodic state of lattice Mach number about a tenth, with every variable
    varying and a field that is not divergence free (the source acts)."""
    x = torch.arange(n, dtype=torch.float64) / n
    X, Y = torch.meshgrid(x, x, indexing="ij")
    tau = 2.0 * math.pi
    return {
        "density": 1.0 + 0.1 * torch.cos(tau * X) * torch.sin(tau * Y),
        "velocity": 0.03 * torch.stack([-torch.sin(tau * Y), torch.sin(tau * X + 0.4)]),
        "magnetic_field": 0.03
        * torch.stack(
            [
                torch.cos(tau * Y + 0.3) + 0.5 * torch.sin(tau * X),
                torch.sin(2.0 * tau * X) + 0.5 * torch.cos(tau * (X + Y)),
            ]
        ),
        "pressure": 0.004 * (1.0 + 0.2 * torch.sin(tau * (X + Y))),
    }


def batched(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The state with a batch axis, and a channel axis for the scalars."""
    return {
        name: (
            field[None, None] if name in {"density", "pressure", "psi"} else field[None]
        )
        for name, field in state.items()
    }


@pytest.mark.parametrize("shift", ["[0.0,0.0]", "[0.3,0.1]"])
def test_each_population_carries_its_variable_and_its_flux(shift: str) -> None:
    """``sum_i f_i = Q`` and ``sum_i f_i c_i = Phi`` in the lab frame, on a shifted
    lattice too, for the density, the momentum, the energy and the field, against the
    flux of ideal MHD written out component by component."""
    n = 5
    solver = fresh_solver_for(
        CASE,
        f"++case.discretization.spatial.grid=[{n},{n}]",
        f"++case.lattice.shifts={shift}",
    )
    solver = kinetic_solver_of(solver)
    state = smooth_state(n)
    with torch.no_grad(), solver_units(solver):
        fields = solver.make_fields(observables=batched(state), units="lattice")
        for label in ("F", "Gmom", "G", "Gmag"):
            solver.equilibria[label](fields)
        links = solver.lattice.velocities.double()
        populations = {
            label: fields.dists[f"{label}eq"] for label in ("F", "Gmom", "G", "Gmag")
        }
    q = vlbm_oracle.conserved(
        state["density"],
        state["velocity"],
        state["magnetic_field"],
        state["pressure"],
        GAMMA,
    )
    flux = vlbm_oracle.fluxes(q, GAMMA)
    # (component, population, node axis of the population, first component index)
    layout = [
        (0, "F", None),
        (1, "Gmom", 0),
        (2, "Gmom", 1),
        (3, "G", None),
        (4, "Gmag", 0),
        (5, "Gmag", 1),
    ]
    for k, label, part in layout:
        f = populations[label][0]
        f = f if part is None else f[part]  # (Q, x, y)
        torch.testing.assert_close(f.sum(dim=0), q[k], rtol=1e-13, atol=1e-13)
        for a in range(2):
            first = (f * links[:, a].view(-1, 1, 1)).sum(dim=0)
            torch.testing.assert_close(
                first, flux[k][a], rtol=1e-12, atol=1e-13, msg=lambda m: f"{label}: {m}"
            )


@pytest.mark.parametrize(
    "magnetic", [None, 0.02], ids=["one_time", "magnetic_relaxation_excess"]
)
def test_a_step_is_the_vectorial_lbm_of_the_paper(magnetic: float | None) -> None:
    """The recorded state after each of 12 steps equals an independent torch
    implementation of the physics (collide at ``tau = 1/2 + excess``, the magnetic
    populations at ``1/2 + magnetic_relaxation_excess`` when the case states one, the
    Powell source of the divergence the lattice keeps, a roll as the stream) to
    roundoff."""
    n, steps = 24, 12
    overrides = (f"++case.discretization.spatial.grid=[{n},{n}]",)
    if magnetic is not None:
        overrides += (
            f"++case.physics.parameters.magnetic_relaxation_excess={magnetic}",
        )
    solver = fresh_solver_for(CASE, *overrides)
    state = smooth_state(n)
    recorded = rollout_from_observables(
        solver,
        batched(state),
        steps=steps,
        record_observables=["density", "velocity", "magnetic_field", "pressure"],
        equilibrium_start=True,
    )
    expected = vlbm_oracle.run(
        state["density"],
        state["velocity"],
        state["magnetic_field"],
        state["pressure"],
        gamma=GAMMA,
        excess=EXCESS,
        excess_magnetic=EXCESS if magnetic is None else magnetic,
        steps=steps,
    )
    rho, mx, my, energy, bx, by = expected
    last = steps - 1

    def seen(name: str, channel: int) -> torch.Tensor:
        return recorded[name][0, channel, last]

    torch.testing.assert_close(seen("density", 0), rho, rtol=0.0, atol=1e-13)
    torch.testing.assert_close(seen("velocity", 0), mx / rho, rtol=0.0, atol=1e-13)
    torch.testing.assert_close(seen("velocity", 1), my / rho, rtol=0.0, atol=1e-13)
    torch.testing.assert_close(seen("magnetic_field", 0), bx, rtol=0.0, atol=1e-13)
    torch.testing.assert_close(seen("magnetic_field", 1), by, rtol=0.0, atol=1e-13)
    pressure = (GAMMA - 1.0) * (
        energy - 0.5 * (mx**2 + my**2) / rho - 0.5 * (bx**2 + by**2)
    )
    torch.testing.assert_close(seen("pressure", 0), pressure, rtol=0.0, atol=1e-13)


def test_a_uniform_state_with_a_field_does_not_move() -> None:
    n = 8
    solver = fresh_solver_for(CASE, f"++case.discretization.spatial.grid=[{n},{n}]")
    ones = torch.ones(1, 1, n, n, dtype=torch.float64)
    state = {
        "density": 1.3 * ones,
        "velocity": torch.cat([0.02 * ones, -0.01 * ones], dim=1),
        "magnetic_field": torch.cat([0.03 * ones, 0.01 * ones], dim=1),
        "pressure": 0.005 * ones,
    }
    recorded = rollout_from_observables(solver, state, steps=30)
    for name, initial in state.items():
        torch.testing.assert_close(
            recorded[name][..., -1, :, :],
            initial,
            rtol=0.0,
            atol=1e-14,
            msg=lambda m: f"{name}: {m}",
        )


def wave_phase(profile: torch.Tensor, k: float) -> float:
    """The phase ``theta`` of ``A sin(k x - theta)`` fitted to a profile along x."""
    x = torch.arange(profile.numel(), dtype=torch.float64)
    sine = float((profile * torch.sin(k * x)).sum())
    cosine = float((profile * torch.cos(k * x)).sum())
    return math.atan2(-cosine, sine)


def travelling_wave_phase(
    *, perturb: dict[str, torch.Tensor], base: dict[str, float], watch: tuple[str, int]
) -> tuple[float, float]:
    """
    The phase a linear wave on a uniform state has moved in 200 steps, and the ``k T``
    that converts it to a speed.

    A box 64 cells long and 4 wide, periodic.
    """
    n_x, n_y, steps = 64, 4, 200
    k = 2.0 * math.pi / n_x
    run_cfg = compose_case(CASE)
    apply_periodic_box(run_cfg, (n_x, n_y), steps=steps)
    solver, _ = build_solver(run_cfg)
    x = torch.arange(n_x, dtype=torch.float64)
    sine = torch.sin(k * x).view(1, 1, n_x, 1).expand(1, 1, n_x, n_y)
    ones = torch.ones(1, 1, n_x, n_y, dtype=torch.float64)
    zeros = torch.zeros_like(ones)

    def channel(name: str, component: int) -> torch.Tensor:
        return perturb.get(f"{name}{component}", zeros) * sine

    state = {
        "density": base["density"] * ones + channel("density", 0),
        "velocity": torch.cat(
            [base["ux"] * ones + channel("u", 0), channel("u", 1)], dim=1
        ),
        "magnetic_field": torch.cat(
            [base["bx"] * ones + channel("b", 0), channel("b", 1)], dim=1
        ),
        "pressure": base["pressure"] * ones + channel("pressure", 0),
    }
    recorded = rollout_from_observables(
        solver, state, steps=steps, record_observables=[watch[0]]
    )
    profile = recorded[watch[0]][0, watch[1], steps - 1, :, 0]
    return wave_phase(profile - profile.mean(), k), k * steps


def test_an_alfven_wave_travels_at_the_alfven_speed() -> None:
    """``delta u_y = -delta B_y / sqrt(rho)`` on a field ``B_0`` along x moves at ``B_0
    / sqrt(rho)`` and nothing else (the Walén relation), to the 1 % the lattice's
    dispersion at 64 cells a wavelength leaves (it measures 6e-5)."""
    rho, b0, a = 1.0, 0.04, 1e-4
    phase, kt = travelling_wave_phase(
        perturb={"u1": torch.tensor(a), "b1": torch.tensor(-a * math.sqrt(rho))},
        base={"density": rho, "ux": 0.0, "bx": b0, "pressure": 0.003},
        watch=("velocity", 1),
    )
    assert phase / kt == pytest.approx(b0 / math.sqrt(rho), rel=0.01)


def test_a_sound_wave_travels_at_the_sound_speed() -> None:
    """A right-going acoustic perturbation (``delta u = c delta rho / rho``, ``delta p =
    c^2 delta rho``) of a gas with no field moves at ``sqrt(gamma p / rho)``."""
    rho, p, a = 1.0, 0.003, 1e-4
    c = math.sqrt(GAMMA * p / rho)
    phase, kt = travelling_wave_phase(
        perturb={
            "u0": torch.tensor(a),
            "density0": torch.tensor(a * rho / c),
            "pressure0": torch.tensor(a * c * rho),
        },
        base={"density": rho, "ux": 0.0, "bx": 0.0, "pressure": p},
        watch=("velocity", 0),
    )
    assert phase / kt == pytest.approx(c, rel=0.01)


def test_the_populations_have_one_component_per_axis_in_three_dimensions() -> None:
    """The z-marginal of D3Q27 is D2Q9: a flow with ``u_z = B_z = 0`` uniform in ``z``
    is the two-dimensional run (the fluxes, the Powell source, the stream of the vector
    populations are written for any ``D``)."""
    n, n_z, steps = 10, 4, 15
    state = smooth_state(n)
    record = ["density", "velocity", "magnetic_field", "pressure"]
    plane = fresh_solver_for(CASE, f"case.discretization.spatial.grid=[{n},{n}]")
    box = fresh_solver_for(
        CASE,
        f"case.discretization.spatial.grid=[{n},{n},{n_z}]",
        "case.lattice.type=D3Q27",
        "case.lattice.shifts=[0.0,0.0,0.0]",
        "++case.boundary_conditions.Periodic.axes=[x,y,z]",
    )

    def along_z(field: torch.Tensor) -> torch.Tensor:
        return field.unsqueeze(-1).expand(*field.shape, n_z)

    zero = torch.zeros(1, n, n, n_z, dtype=torch.float64)
    in_plane = rollout_from_observables(
        plane,
        batched(state),
        steps=steps,
        record_observables=record,
        equilibrium_start=True,
    )
    in_box = rollout_from_observables(
        box,
        {
            "density": along_z(state["density"])[None, None],
            "velocity": torch.cat([along_z(state["velocity"]), zero])[None],
            "magnetic_field": torch.cat([along_z(state["magnetic_field"]), zero])[None],
            "pressure": along_z(state["pressure"])[None, None],
        },
        steps=steps,
        record_observables=record,
        equilibrium_start=True,
    )
    for name in record:
        seen = in_box[name][:, : in_plane[name].shape[1]]
        for z in range(n_z):
            torch.testing.assert_close(
                seen[..., z],
                in_plane[name],
                rtol=0.0,
                atol=1e-13,
                msg=lambda m: f"{name}: {m}",
            )
    for name in ("velocity", "magnetic_field"):
        torch.testing.assert_close(
            in_box[name][:, 2], torch.zeros_like(in_box[name][:, 2])
        )


def out_of_plane_state(n: int) -> dict[str, torch.Tensor]:
    """`smooth_state` with a velocity and a field along z that vary in the plane."""
    state = smooth_state(n)
    x = torch.arange(n, dtype=torch.float64) / n
    X, Y = torch.meshgrid(x, x, indexing="ij")
    tau = 2.0 * math.pi
    u_z = 0.02 * torch.sin(tau * (X + Y) + 0.2)
    b_z = 0.02 * torch.cos(tau * (X - 2.0 * Y))
    return {
        **state,
        "velocity": torch.cat([state["velocity"], u_z[None]]),
        "magnetic_field": torch.cat([state["magnetic_field"], b_z[None]]),
    }


def test_out_of_plane_components_on_a_plane_are_those_of_a_slab_one_cell_thick() -> (
    None
):
    """
    ``physics.parameters.dimension: 3`` on a two-dimensional grid gives ``u_z`` and
    ``B_z`` on D2Q9: it steps like D3Q27 on a slab one cell thick, to rounding.

    The populations of the slab that stream along z land on their own cell, and the
    marginal of D3Q27 over ``c_z`` is D2Q9, so the two are one scheme.
    """
    n, steps = 10, 15
    state = out_of_plane_state(n)
    record = ["density", "velocity", "magnetic_field", "pressure"]
    plane = fresh_solver_for(
        CASE,
        f"case.discretization.spatial.grid=[{n},{n}]",
        "++case.physics.parameters.dimension=3",
    )
    slab = fresh_solver_for(
        CASE,
        f"case.discretization.spatial.grid=[{n},{n},1]",
        "case.lattice.type=D3Q27",
        "case.lattice.shifts=[0.0,0.0,0.0]",
        "++case.boundary_conditions.Periodic.axes=[x,y,z]",
    )
    on_plane = rollout_from_observables(
        plane,
        batched(state),
        steps=steps,
        record_observables=record,
        equilibrium_start=True,
    )
    in_slab = rollout_from_observables(
        slab,
        {
            "density": state["density"][None, None, ..., None],
            "velocity": state["velocity"][None, ..., None],
            "magnetic_field": state["magnetic_field"][None, ..., None],
            "pressure": state["pressure"][None, None, ..., None],
        },
        steps=steps,
        record_observables=record,
        equilibrium_start=True,
    )
    assert on_plane["velocity"].shape[1] == 3
    for name in record:
        torch.testing.assert_close(
            in_slab[name][..., 0],
            on_plane[name],
            rtol=0.0,
            atol=1e-13,
            msg=lambda m: f"{name}: {m}",
        )
    assert float(on_plane["velocity"][:, 2].abs().max()) > 1e-3
    assert float(on_plane["magnetic_field"][:, 2].abs().max()) > 1e-3


def test_a_circularly_polarised_alfven_wave_keeps_the_magnitude_of_the_field() -> None:
    """
    ``B = B_0 x + b (cos, sin)(k x - omega t)`` with ``u = -B_perp / sqrt(rho)`` is an
    exact solution of ideal MHD at any amplitude, and ``|B|``, ``rho`` and ``p`` stay
    uniform. It needs ``B_y`` and ``B_z`` at once, so only out-of-plane components carry
    it. The scheme moves the wave at the Alfvén speed (1e-3), damps it by under 2 % in 100
    steps and keeps ``|B|`` to rounding.
    """
    n_x, n_y, steps = 32, 4, 100
    k = 2.0 * math.pi / n_x
    rho, b0, b, pressure = 1.0, 0.04, 0.02, 0.003
    run_cfg = compose_case(CASE, ("++case.physics.parameters.dimension=3",))
    apply_periodic_box(run_cfg, (n_x, n_y), steps=steps)
    solver, _ = build_solver(run_cfg)
    phase = (k * torch.arange(n_x, dtype=torch.float64)).view(n_x, 1).expand(n_x, n_y)
    ones = torch.ones(n_x, n_y, dtype=torch.float64)
    perpendicular = torch.stack([b * torch.cos(phase), b * torch.sin(phase)])
    recorded = rollout_from_observables(
        solver,
        {
            "density": (rho * ones)[None, None],
            "velocity": torch.cat([torch.zeros_like(ones)[None], -perpendicular])[None]
            / math.sqrt(rho),
            "magnetic_field": torch.cat([(b0 * ones)[None], perpendicular])[None],
            "pressure": (pressure * ones)[None, None],
        },
        steps=steps,
        record_observables=["magnetic_field", "density", "pressure"],
    )
    field = recorded["magnetic_field"][0, :, steps - 1]
    magnitude = field.pow(2).sum(0).sqrt()
    assert float(magnitude.max() - magnitude.min()) < 1e-12
    transverse = torch.complex(field[1, :, 0], field[2, :, 0])
    mode = (transverse * torch.exp(-1j * k * torch.arange(n_x))).mean()
    assert -torch.angle(mode) / (k * steps) == pytest.approx(
        b0 / math.sqrt(rho), rel=1e-3
    )
    assert abs(mode) == pytest.approx(b, rel=0.02)
    for name in ("density", "pressure"):
        spread = recorded[name][0, 0, steps - 1]
        assert float(spread.max() - spread.min()) < 1e-12


def test_a_finite_volume_step_has_no_out_of_plane_components() -> None:
    with pytest.raises(ValueError, match="out-of-plane"):
        fresh_solver_for(FINITE_VOLUME_CASE, "++case.physics.parameters.dimension=3")


def test_a_surrogate_has_no_out_of_plane_components() -> None:
    with pytest.raises(NotImplementedError, match="out-of-plane"):
        surrogate_for(CASE, "++case.physics.parameters.dimension=3", model="block_cnn")


def test_a_periodic_box_is_accepted() -> None:
    physics = narrow(kinetic_solver_of(solver_for(CASE)).physics, LBMPhysics)

    assert (
        physics.require_domain(
            periodic_axes=frozenset({0, 1}),
            obstacles=case_obstacles(),
            decomposed=False,
            conditions=[],
        )
        is None
    )


def test_an_open_face_is_refused() -> None:
    """The face conditions are built for the populations of the other physics."""
    physics = narrow(kinetic_solver_of(solver_for(CASE)).physics, LBMPhysics)

    with pytest.raises(NotImplementedError, match="periodic"):
        physics.require_domain(
            periodic_axes=frozenset({0}),
            obstacles=case_obstacles(),
            decomposed=False,
            conditions=[],
        )


def test_an_obstacle_is_refused() -> None:
    physics = narrow(kinetic_solver_of(solver_for(CASE)).physics, LBMPhysics)
    wall = Box([0, 0], [0, 7], (8, 8), CPU64, WallConditionConfig())

    with pytest.raises(NotImplementedError, match="obstacle"):
        physics.require_domain(
            periodic_axes=frozenset({0, 1}),
            obstacles=case_obstacles(wall),
            decomposed=False,
            conditions=[],
        )


@pytest.mark.parametrize(
    "parameters",
    [
        {"specific_heat_ratio": 1.0, "relaxation_excess": 0.0034},
        {"specific_heat_ratio": 5 / 3, "relaxation_excess": 0.0},
        {"specific_heat_ratio": 5 / 3},
        {
            "specific_heat_ratio": 5 / 3,
            "relaxation_excess": 0.0034,
            "cleaning_speed": 1.0,
        },
        {
            "specific_heat_ratio": 5 / 3,
            "relaxation_excess": 0.0034,
            "cleaning_damping": 0.0,
        },
    ],
    ids=[
        "isothermal-gas",
        "no-stabilising-diffusion",
        "no-relaxation",
        "waves-at-the-lattice-speed",
        "no-damping-time",
    ],
)
def test_the_parameters_refuse_what_the_physics_cannot_step(
    parameters: dict[str, float],
) -> None:
    with pytest.raises(ValueError, match="parameters"):
        validate_physics_config({"type": "compressible_mhd", "parameters": parameters})


def test_the_cleaning_speed_is_a_share_of_the_reference_speed_of_the_lattice() -> None:
    """``c_h = share sqrt(theta)``: ``theta`` is 1/3 on D2Q9 and 1 on D2Q16, so the
    share is not the speed on the first."""
    speeds = {}
    for case in (CASE, FINITE_VOLUME_CASE):
        solver = solver_for(case)
        solver = kinetic_solver_of(solver)
        parameters = solver.context.physics_parameters_as(
            CompressibleMhdPhysicsParameters, reader="a test", case_units=True
        )
        speeds[case] = (
            float(parameters.cleaning_speed),
            float(solver.lattice.reference_temperature),
        )
    assert speeds[CASE][1] == pytest.approx(1.0 / 3.0)
    assert speeds[CASE][0] == pytest.approx(CLEANING_SPEED * math.sqrt(1.0 / 3.0))
    assert speeds[FINITE_VOLUME_CASE] == pytest.approx((CLEANING_SPEED, 1.0))


def random_field(n: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(2, n, n, generator=generator, dtype=torch.float64)


def test_the_divergence_the_lattice_keeps_is_the_first_moment_of_its_links() -> None:
    """``physics.stencil.divergence`` is the link-by-link sum of the oracle, and its
    Fourier symbol (``divergence_symbols``, what a field is made with) is what it does
    to a plane wave."""
    n = 12
    physics = CompressibleMhd.require(
        kinetic_solver_of(solver_for(CASE)).physics, reader="a test"
    )
    field = random_field(n, 1)

    kept = physics.stencil.divergence(field[None])[0, 0]

    torch.testing.assert_close(
        kept, vlbm_oracle.lattice_divergence(field), rtol=1e-13, atol=1e-13
    )
    waves = torch.meshgrid(
        *(2.0 * math.pi * torch.fft.fftfreq(n, dtype=torch.float64),) * 2,
        indexing="ij",
    )
    d_x, d_y = physics.divergence_symbols(waves)
    spectrum = torch.fft.fftn(field, dim=(1, 2))
    torch.testing.assert_close(
        torch.fft.ifftn(d_x * spectrum[0] + d_y * spectrum[1]).real,
        kept,
        rtol=1e-12,
        atol=1e-12,
    )
    # nine points: the closed form of D2Q9 along x is i sin kx (2 + cos ky) / 3
    torch.testing.assert_close(
        d_x, 1j * torch.sin(waves[0]) * (2.0 + torch.cos(waves[1])) / 3.0
    )


def test_the_powell_source_of_the_lattice_vanishes_on_a_field_without_the_divergence_it_keeps() -> (
    None
):
    """
    On a field made with the lattice's own divergence the source is zero, where the
    central difference it replaces is not (it would put a divergence in, and drift the
    energy); on any other field it is ``-div B (0, B, u .

    B, u)``, the divergence that of the populations' field.
    """
    n = 16
    physics_case = solver_for(CASE)
    solver = kinetic_solver_of(physics_case)
    physics = CompressibleMhd.require(solver.physics, reader="a test")
    state = smooth_state(n)
    own = physics.solenoidal_field(
        0.02
        * torch.cos(2.0 * math.pi * torch.arange(n, dtype=torch.float64) / n).view(n, 1)
        * torch.sin(4.0 * math.pi * torch.arange(n, dtype=torch.float64) / n).view(1, n)
    )

    def rates_of(field: torch.Tensor) -> dict[str, torch.Tensor]:
        observed = {**batched(state), "magnetic_field": field[None]}
        with torch.no_grad(), solver_units(physics_case):
            fields = solver.make_fields(observables=observed, units="lattice")
            fields = solver.seed_populations_from_observables(fields, settle=False)
            source = physics.moment_source(fields, {})
        return dict(source.zeroth)

    free = rates_of(own)
    other = rates_of(state["magnetic_field"])
    div = vlbm_oracle.lattice_divergence(state["magnetic_field"])
    expected = -div * state["magnetic_field"]

    assert set(free) == {"momentum_density", "energy_density", "magnetic_field"}
    for rate in free.values():
        assert float(rate.abs().max()) < 1e-15
    assert float(vlbm_oracle.divergence(own).abs().max()) > 1e-4
    torch.testing.assert_close(
        other["momentum_density"][0], expected, rtol=1e-12, atol=1e-14
    )


# --------------------------------------------------------------------------- #
# The finite-volume solver: the finite-volume step of the same physics
# --------------------------------------------------------------------------- #

FINITE_VOLUME_EXCESS = 0.02
"""``relaxation_excess`` of the finite-volume case."""
FINITE_VOLUME_LAYOUT = (
    ("ft", None),
    ("mt", 0),
    ("mt", 1),
    ("gt", None),
    ("ht", 0),
    ("ht", 1),
)
"""The population and the component of it that is the zeroth moment of each of ``(rho,
rho u, rho v, E, Bx, By)``."""


def variable(dists: Mapping[str, torch.Tensor], label: str, component: int | None):
    """The scalar variable ``(B, Q, *grid)`` a population (or a component of a vector
    one, ``(B, components, Q, *grid)``) carries."""
    return dists[label] if component is None else dists[label][:, component]


def finite_volume_fields(
    run_overrides: tuple[str, ...],
    state: dict[str, torch.Tensor],
    case: str = FINITE_VOLUME_CASE,
) -> tuple[Fields, FiniteVolumeSolver]:
    """The carrier of *state* on a finite-volume solver of the case, equilibrium populations, and
    the solver that holds it (the boundary the case asked for is staged on it)."""
    run_cfg = compose_case(case, run_overrides)
    solver, _ = build_solver(run_cfg)
    solver = finite_volume_solver(solver)
    with solver_default_dtype(solver):
        observables = {
            name: value.to(solver.numeric.dtype)
            for name, value in batched(state).items()
        }
        observables["internal_energy"] = observables["pressure"] / (GAMMA - 1.0)
        observables.setdefault("psi", torch.zeros_like(observables["density"]))
        assert isinstance(solver.physics, CompressibleMhd)
        observables["temperature"] = observables["pressure"] / observables["density"]
        fields = solver.make_fields(dists={}, mesoscopic={}, observables=observables)
        stage_boundary(fields, InitializeContext.from_run(run_cfg), solver=solver)
        return solver.seed_populations_from_observables(fields, settle=False), solver


def test_each_finite_volume_population_carries_its_variable_and_its_flux() -> None:
    """``sum_i f_i = Q`` and ``sum_i f_i v_i = Phi`` on the D2Q16 nodes of the lattice,
    for the density, each component of the momentum and of the field (a vector population holds
    them all) and the energy, against the flux of ideal MHD written out component by
    component."""
    n = 6
    state = smooth_state(n)
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (f"++case.discretization.spatial.grid=[{n},{n}]",),
            state,
        )
        kinetics = solver.kinetics
        u, temperature = (
            fields.observables["velocity"],
            fields.observables["temperature"],
        )
        nodes = kinetics.population_velocities(u, temperature)
        q = vlbm_oracle.conserved(
            state["density"],
            state["velocity"],
            state["magnetic_field"],
            state["pressure"],
            GAMMA,
        )
        flux = vlbm_oracle.fluxes(q, GAMMA)
        for k, (label, component) in enumerate(FINITE_VOLUME_LAYOUT):
            f = variable(fields.dists, label, component)
            torch.testing.assert_close(f.sum(dim=1)[0], q[k], rtol=1e-13, atol=1e-13)
            first = (f.unsqueeze(2) * nodes[label]).sum(dim=1)[0]
            for a in range(2):
                torch.testing.assert_close(
                    first[a],
                    flux[k][a],
                    rtol=1e-12,
                    atol=1e-13,
                    msg=lambda m: f"{label}: {m}",
                )


def test_the_finite_volume_observables_are_the_state_its_populations_sum_to() -> None:
    """The density, velocity, field, pressure and temperature come back from the
    populations alone, whatever the carrier held."""
    n = 6
    state = smooth_state(n)
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (f"++case.discretization.spatial.grid=[{n},{n}]",), state
        )
        for name in (
            "density",
            "velocity",
            "magnetic_field",
            "pressure",
            "temperature",
        ):
            fields.observables[name] = torch.full_like(fields.observables[name], 7.0)
        solver.kinetics.conserved_from_pops(fields)
    for name, value in state.items():
        recovered = fields.observables[name][0]
        torch.testing.assert_close(
            recovered.reshape(value.shape),
            value,
            rtol=1e-12,
            atol=1e-13,
            msg=lambda m: f"{name}: {m}",
        )
    torch.testing.assert_close(
        fields.observables["temperature"][0, 0],
        state["pressure"] / state["density"],
        rtol=1e-12,
        atol=1e-13,
    )


MAGNETIC_EXCESS = 0.3
"""A ``magnetic_relaxation_excess`` well apart from the case's ``0.02``."""


def test_the_magnetic_populations_relax_by_their_own_excess_of_the_step() -> None:
    """
    The collided and the bar-plus populations of the finite-volume step, written out.

    per population: ``a f + b f^eq`` with ``a = (2 tau - dt) / (2 tau + dt)``, ``b = 2 dt /
    (2 tau + dt)``, and ``((4 tau - dt) f + 3 dt f^eq) / (2 (2 tau + dt))``, ``tau`` the
    excess times ``dt``: ``magnetic_relaxation_excess`` for the field and the cleaning
    scalar, ``relaxation_excess`` for the others.
    """
    n, dt = 6, 0.01
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (
                f"++case.discretization.spatial.grid=[{n},{n}]",
                f"++case.physics.parameters.magnetic_relaxation_excess={MAGNETIC_EXCESS}",
            ),
            psi_state(n),
        )
        equilibria = solver.kinetics.cell_equilibria_for_collide(fields)
        generator = torch.Generator().manual_seed(2)
        for label, equilibrium in equilibria.items():
            noise = torch.rand(
                equilibrium.shape, generator=generator, dtype=torch.float64
            )
            fields.dists[label] = equilibrium + 0.01 * (noise - 0.5)
        tilde = {label: fields.dists[label].clone() for label in equilibria}
        collided = solver.collision.collide_populations(
            fields, equilibria, solver.numeric.tensor(dt), None, None
        )
        bar = bar_plus_from_tilde(
            fields,
            equilibria,
            heat=collided.heat,
            taus=collided.taus,
            mass_label=solver.kinetics.populations.mass_label,
            dt=dt,
        )
    for label, equilibrium in equilibria.items():
        excess = MAGNETIC_EXCESS if label in ("ht", "pt") else FINITE_VOLUME_EXCESS
        tau = excess * dt
        # the step records the time each population relaxed at, its own
        recorded = fields.mesoscopic[viscous_time_key(label)]
        assert float(recorded.flatten()[0]) == pytest.approx(tau, rel=1e-12), label
        torch.testing.assert_close(
            collided.populations[label],
            (2 * tau - dt) / (2 * tau + dt) * tilde[label]
            + 2 * dt / (2 * tau + dt) * equilibrium,
            rtol=1e-13,
            atol=1e-14,
            msg=lambda m: f"collide {label}: {m}",
        )
        torch.testing.assert_close(
            bar[label],
            ((4 * tau - dt) * tilde[label] + 3 * dt * equilibrium)
            / (2 * (2 * tau + dt)),
            rtol=1e-13,
            atol=1e-14,
            msg=lambda m: f"bar-plus {label}: {m}",
        )


def test_the_magnetic_populations_relax_by_the_one_excess_unless_the_case_says_otherwise() -> (
    None
):
    """Unset, ``magnetic_relaxation_excess`` is ``relaxation_excess``, and the times the
    physics names for the field and ``psi`` are the one ``viscous_time`` returns."""
    dt = solver_dt = torch.tensor(0.02, dtype=torch.float64)
    physics = CompressibleMhd.require(
        kinetic_solver_of(solver_for(FINITE_VOLUME_CASE)).physics, reader="a test"
    )
    stated = CompressibleMhd.require(
        kinetic_solver_of(
            solver_for(
                FINITE_VOLUME_CASE,
                f"++case.physics.parameters.magnetic_relaxation_excess={MAGNETIC_EXCESS}",
            )
        ).physics,
        reader="a test",
    )

    variance = torch.tensor(1.0, dtype=torch.float64)
    one = physics.viscous_time({}, dt=solver_dt, node_variance=variance)
    unset = physics.viscous_times({}, dt=dt, node_variance=variance)
    own = stated.viscous_times({}, dt=dt, node_variance=variance)

    assert float(one) == pytest.approx(FINITE_VOLUME_EXCESS * 0.02, rel=1e-14)
    assert set(unset) == set(own) == set(physics.populations.labels)
    for label in ("ft", "mt", "gt"):
        assert unset[label] is unset["ft"]
        assert float(own[label]) == float(one)
    for label in ("ht", "pt"):
        assert float(unset[label]) == float(one)
        assert float(own[label]) == pytest.approx(MAGNETIC_EXCESS * 0.02, rel=1e-14)


def population_totals(
    fields: Fields, solver: FiniteVolumeSolver
) -> dict[str, torch.Tensor]:
    """The sum over the box of the zeroth moment of each population that conserves its
    variable (the density, each component of the momentum and of the field, the energy),
    by label: ``(components,)`` for a vector population."""
    populations = solver.kinetics.populations
    totals = {}
    for label in ("ft", "mt", "gt", "ht"):
        node_axis = 2 if populations.named(label).vector else 1
        zeroth = fields.dists[label].sum(dim=node_axis)
        totals[label] = zeroth.sum(
            dim=tuple(range(zeroth.ndim - 2, zeroth.ndim))
        ).flatten()
    return totals


def test_the_split_flux_of_a_face_is_one_set_of_numbers_for_both_cells_for_every_population() -> (
    None
):
    """A face takes the kinetic flux-vector splitting of its two cells, the populations
    of each on the lattice's nodes: the zeroth moment of what is handed to each side is
    the half-range sum ``sum_{v_n > 0} v_n f^L + sum_{v_n < 0} v_n f^R``, for the density
    and the energy and for each component of the momentum and of the field (the vector
    populations of this model), between cells whose states are far apart."""
    n = 8
    state = smooth_state(n)
    state["velocity"] = 12.0 * state["velocity"]
    state["pressure"] = state["pressure"] * (1.0 + 30.0 * (state["density"] - 0.9))
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (f"++case.discretization.spatial.grid=[{n},{n}]",),
            state,
        )
        kinetics = solver.kinetics
        observables = fields.observables
        sides = [
            SplitSide(
                {
                    label: population.roll(-shift, dims=-2)
                    for label, population in fields.dists.items()
                    if label in kinetics.populations.labels
                },
                observables["velocity"].roll(-shift, dims=-2),
                observables["temperature"].roll(-shift, dims=-2),
            )
            for shift in (0, 1)
        ]
        flux = split_face_flux(solver.frames, *sides, axis=0, floor=1e-300)
        nodes = [
            kinetics.population_velocities(
                kinetics.frame_of(side.velocity, side.temperature).velocity,
                kinetics.frame_of(side.velocity, side.temperature).temperature,
            )
            for side in sides
        ]
    for label in kinetics.populations.labels:
        vector = sides[0].dists[label].ndim == 5
        node_axis = 2 if vector else 1
        left, right = (side.dists[label] for side in sides)
        vn_left = nodes[0][label][:, :, 0]
        vn_right = nodes[1][label][:, :, 0]
        if vector:
            vn_left, vn_right = vn_left.unsqueeze(1), vn_right.unsqueeze(1)
        half_range = (torch.where(vn_left > 0, vn_left * left, 0.0)).sum(
            dim=node_axis
        ) + (torch.where(vn_right < 0, vn_right * right, 0.0)).sum(dim=node_axis)
        for side in (0, 1):
            torch.testing.assert_close(
                flux[side][label].sum(dim=node_axis),
                half_range,
                rtol=1e-11,
                atol=1e-13,
                msg=lambda m: f"{label}, side {side}: {m}",
            )


def test_the_viscous_time_of_a_population_of_its_own_is_floored_like_the_shared_one() -> (
    None
):
    """A magnetic excess under the roundoff of the step relaxes the field at the floor
    ``eps dt``, and the gas at its own time, which is above it."""
    n = 6
    dt = 1e-2
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (
                f"++case.discretization.spatial.grid=[{n},{n}]",
                "++case.physics.parameters.magnetic_relaxation_excess=1e-30",
            ),
            smooth_state(n),
        )
        collision = solver.collision
        collision.viscous_time(fields, dt)
        taus = collision.population_taus(fields, dt)

    floor = solver.numeric.eps * dt
    for label in ("ht", "pt"):
        assert float(taus[label].min()) == floor, label
        assert float(taus[label].max()) == floor, label
    assert float(taus["ft"].min()) == pytest.approx(
        FINITE_VOLUME_EXCESS * dt, rel=1e-13
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "case", [FINITE_VOLUME_CASE, SL_CASE], ids=["face_flux", "semi_lagrangian"]
)
def test_a_wave_of_the_field_decays_by_the_excess_of_the_magnetic_populations(
    case: str,
) -> None:
    """The standing mode of the field at rest (the gas stays at rest to second order, so
    only the magnetic populations act) with ``magnetic_relaxation_excess`` 0.3 and the
    gas at 0.02 is the same mode with every population at 0.3, to 1e-6 of what the two
    excesses differ by (1e-4 of the amplitude of the wave at least); every site of the
    step that relaxes a population acts on it, the face-flux transport's three
    included."""
    n_x, n_y, a = 32, 8, 1e-3
    k = 2.0 * math.pi
    x = (torch.arange(n_x, dtype=torch.float64) + 0.5) / n_x
    ones = torch.ones(n_x, n_y, dtype=torch.float64)
    sine = torch.sin(k * x).view(n_x, 1).expand(n_x, n_y)
    state = {
        "density": ones,
        "velocity": torch.zeros(2, n_x, n_y, dtype=torch.float64),
        "magnetic_field": torch.stack([0.1 * ones + a * sine, 0.0 * ones]),
        "pressure": 0.2 * ones,
    }
    parameters = "++case.physics.parameters."

    def amplitude(*overrides: str) -> float:
        with torch.no_grad():
            fields, solver = finite_volume_fields(
                (
                    f"++case.discretization.spatial.grid=[{n_x},{n_y}]",
                    f"++case.discretization.spatial.length=[1.0,{n_y / n_x}]",
                    f"{parameters}cleaning_damping=1000.0",
                    *overrides,
                ),
                state,
                case,
            )
            elapsed = 0.0
            while elapsed < 1.0:
                fields, accepted = invoke_step(solver, fields)
                assert accepted
                elapsed += solver.step_policy.trial_dt
        field = fields.observables["magnetic_field"][0, 0].mean(dim=1)
        return float((field * sine[:, 0]).sum() * 2.0 / n_x) / a

    low = amplitude()
    high = amplitude(f"{parameters}relaxation_excess={MAGNETIC_EXCESS}")
    mixed = amplitude(f"{parameters}magnetic_relaxation_excess={MAGNETIC_EXCESS}")

    assert abs(low - high) > 1e-4
    assert abs(mixed - high) < 1e-6 * abs(low - high)


def test_the_gas_does_not_feel_the_excess_of_the_magnetic_populations() -> None:
    """With no field every magnetic population is zero, so a sound wave is the same
    whatever ``magnetic_relaxation_excess`` is: bit for bit."""
    n_x, n_y, a = 32, 8, 1e-3
    k = 2.0 * math.pi
    x = (torch.arange(n_x, dtype=torch.float64) + 0.5) / n_x
    ones = torch.ones(n_x, n_y, dtype=torch.float64)
    sine = torch.sin(k * x).view(n_x, 1).expand(n_x, n_y)
    c = math.sqrt(GAMMA * 0.2)
    state = {
        "density": ones + a * sine / c,
        "velocity": torch.stack([a * sine, torch.zeros_like(ones)]),
        "magnetic_field": torch.zeros(2, n_x, n_y, dtype=torch.float64),
        "pressure": 0.2 * ones + a * c * sine,
    }

    def density(*overrides: str) -> torch.Tensor:
        with torch.no_grad():
            fields, solver = finite_volume_fields(
                (
                    f"++case.discretization.spatial.grid=[{n_x},{n_y}]",
                    f"++case.discretization.spatial.length=[1.0,{n_y / n_x}]",
                    *overrides,
                ),
                state,
            )
            for _ in range(20):
                fields, accepted = invoke_step(solver, fields)
                assert accepted
        return fields.observables["density"].clone()

    plain = density()
    other = density(
        f"++case.physics.parameters.magnetic_relaxation_excess={MAGNETIC_EXCESS}"
    )

    assert float((plain - 1.0).abs().max()) > 1e-4
    torch.testing.assert_close(other, plain, rtol=0.0, atol=0.0)


def test_the_cleaning_populations_carry_psi_its_flux_and_the_energy_of_psi() -> None:
    """On the nodes of the fixed gauge: ``sum pt = psi`` and its first moment ``c_h^2 B``;
    the field's flux gains ``psi`` on its diagonal, ``u_a B_k - B_a u_k + psi delta_ka``;
    the energy population holds ``E + psi^2 / 2 c_h^2`` and its flux gains ``psi B``."""
    n = 6
    state = psi_state(n)
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (f"++case.discretization.spatial.grid=[{n},{n}]",), state
        )
        nodes = solver.kinetics.population_velocities(
            fields.observables["velocity"], fields.observables["temperature"]
        )
        dists = fields.dists
    u, b, p, psi = (
        state["velocity"],
        state["magnetic_field"],
        state["pressure"],
        state["psi"],
    )
    q = vlbm_oracle.conserved(state["density"], u, b, p, GAMMA)
    flux = vlbm_oracle.fluxes(q, GAMMA)
    c2 = CLEANING_SPEED**2

    def first(label: str, component: int | None) -> torch.Tensor:
        f = variable(dists, label, component)
        return (f.unsqueeze(2) * nodes[label]).sum(dim=1)[0]

    torch.testing.assert_close(dists["pt"].sum(dim=1)[0], psi, rtol=1e-13, atol=1e-13)
    for axis in range(2):
        torch.testing.assert_close(
            first("pt", None)[axis], c2 * b[axis], rtol=1e-12, atol=1e-13
        )
    energy = q[3] + psi * psi / (2.0 * c2)
    torch.testing.assert_close(
        dists["gt"].sum(dim=1)[0], energy, rtol=1e-13, atol=1e-13
    )
    for axis in range(2):
        torch.testing.assert_close(
            first("gt", None)[axis],
            flux[3][axis] + psi * b[axis],
            rtol=1e-12,
            atol=1e-13,
        )
    for k in range(2):
        for axis in range(2):
            torch.testing.assert_close(
                first("ht", k)[axis],
                flux[4 + k][axis] + (psi if k == axis else 0.0),
                rtol=1e-12,
                atol=1e-13,
            )


def test_the_finite_volume_observables_take_the_energy_of_psi_out_of_the_gas() -> None:
    """The pressure is that of the energy the gas, the field and the motion hold, so the
    energy of ``psi`` the total carries is not part of it, and ``psi`` comes back."""
    n = 6
    state = psi_state(n, amplitude=0.05)
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (f"++case.discretization.spatial.grid=[{n},{n}]",), state
        )
        for name in ("pressure", "temperature", "psi"):
            fields.observables[name] = torch.full_like(fields.observables[name], 7.0)
        solver.kinetics.conserved_from_pops(fields)
    for name in ("pressure", "psi"):
        torch.testing.assert_close(
            fields.observables[name][0, 0],
            state[name],
            rtol=1e-12,
            atol=1e-13,
            msg=lambda m: f"{name}: {m}",
        )


@pytest.mark.parametrize(
    "case", [FINITE_VOLUME_CASE, SL_CASE], ids=["face_flux", "semi_lagrangian"]
)
def test_a_divergence_of_the_field_travels_at_the_cleaning_speed(case: str) -> None:
    """A standing ``div B`` mode ``a sin(k x)`` of a field along ``x`` oscillates as
    ``cos(c_h k t)`` (``d_t psi + c_h^2 div B = 0`` and ``d_t B_x + d_x psi = 0``: the
    wave equation of speed ``c_h``), to the dispersion of the transport (0.3 % face-
    flux, 0.01 % semi-Lagrangian of ``a``), when the decay is out of the way."""
    n_x, n_y, a = 32, 8, 1e-3
    k = 2.0 * math.pi
    x = (torch.arange(n_x, dtype=torch.float64) + 0.5) / n_x
    ones = torch.ones(n_x, n_y, dtype=torch.float64)
    sine = torch.sin(k * x).view(n_x, 1).expand(n_x, n_y)
    state = {
        "density": ones,
        "velocity": torch.zeros(2, n_x, n_y, dtype=torch.float64),
        "magnetic_field": torch.stack([0.1 * ones + a * sine, 0.0 * ones]),
        "pressure": 0.2 * ones,
    }
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (
                f"++case.discretization.spatial.grid=[{n_x},{n_y}]",
                f"++case.discretization.spatial.length=[1.0,{n_y / n_x}]",
                "++case.physics.parameters.cleaning_damping=1000.0",
            ),
            state,
            case,
        )
        elapsed = 0.0
        while elapsed < math.pi / 3.0 / (CLEANING_SPEED * k):
            fields, accepted = invoke_step(solver, fields)
            assert accepted
            elapsed += solver.step_policy.trial_dt
    amplitude = float(
        (fields.observables["magnetic_field"][0, 0].mean(dim=1) * sine[:, 0]).sum()
        * 2.0
        / n_x
    )
    assert amplitude / a == pytest.approx(
        math.cos(CLEANING_SPEED * k * elapsed), abs=5e-3
    )
    assert math.cos(CLEANING_SPEED * k * elapsed) < 0.51


def test_the_pressure_is_what_the_total_energy_leaves_floored() -> None:
    """The closure takes the pressure of ``E - rho |u|^2 / 2 - |B|^2 / 2`` (and the energy of
    ``psi``), and the internal energy it leaves, floored where the difference is not
    positive: the cell whose energy cancelled has the floor for it, which the trial refuses."""
    with torch.no_grad():
        _, solver = finite_volume_fields((), smooth_state(4))
        physics = solver.physics
        assert physics is not None
        # rho |u|^2 / 2 = |B|^2 / 2 = 0.25 in every cell, so the cells differ in E alone:
        # an energy left, one barely left, exactly cancelled and negative
        total = torch.tensor([1.0, 0.5 * 1.002, 0.5, 0.45], dtype=torch.float64)
        cells = total.numel()
        horizontal = torch.tensor([1.0, 0.0], dtype=torch.float64).reshape(1, 2, 1, 1)
        moments = {
            "density": torch.ones(1, 1, cells, 1, dtype=torch.float64),
            "momentum_density": horizontal
            * math.sqrt(0.5)
            * torch.ones(1, 2, cells, 1, dtype=torch.float64),
            "magnetic_field": horizontal
            * math.sqrt(0.5)
            * torch.ones(1, 2, cells, 1, dtype=torch.float64),
            "energy_density": total.reshape(1, 1, cells, 1),
            "psi": torch.zeros(1, 1, cells, 1, dtype=torch.float64),
        }
        observables = physics.get_observables(moments)
        floor = solver.numeric.floor
    expected = (total - 0.5).clamp_min(floor)
    assert expected.tolist() == pytest.approx([0.5, 0.001, floor, floor], abs=1e-12)
    torch.testing.assert_close(
        observables["internal_energy"].reshape(-1), expected, rtol=1e-13, atol=1e-13
    )
    torch.testing.assert_close(
        observables["pressure"].reshape(-1),
        (GAMMA - 1.0) * expected,
        rtol=1e-13,
        atol=1e-13,
    )


def test_a_finite_volume_step_conserves_every_variable_of_a_box_whose_field_has_a_divergence() -> (
    None
):
    """The face fluxes telescope: the totals of the density, momentum, energy, field and
    cleaning scalar of a periodic box do not change in the first step, whatever the
    divergence of the field (the only source, the decay of ``psi``, is zero while ``psi``
    is), and the density keeps its total through 12."""
    n = 16
    state = smooth_state(n)
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (f"++case.discretization.spatial.grid=[{n},{n}]",), state
        )
        parts = (*FINITE_VOLUME_LAYOUT, ("pt", None))
        before = [float(variable(fields.dists, *part).sum()) for part in parts]
        moved_from = fields.dists["mt"].clone()
        fields, accepted = invoke_step(solver, fields)
        assert accepted
        first = [float(variable(fields.dists, *part).sum()) for part in parts]
        for _ in range(11):
            fields, accepted = invoke_step(solver, fields)
            assert accepted
        mass = float(fields.dists["ft"].sum())
    for part, b, a in zip(parts, before, first, strict=True):
        assert a == pytest.approx(b, rel=1e-11, abs=1e-13), part
    assert mass == pytest.approx(before[0], rel=1e-12)
    assert float((fields.dists["mt"] - moved_from).abs().max()) > 1e-6
    # the divergence of the field made psi, which the step carries
    assert float(fields.dists["pt"].sum(dim=1).abs().max()) > 1e-9


def psi_state(n: int, amplitude: float = 0.02) -> dict[str, torch.Tensor]:
    """The smooth state with a cleaning scalar that varies, has a mean and is not small
    against the field, so that its terms in the fluxes and the energy show."""
    state = smooth_state(n)
    x = torch.arange(n, dtype=torch.float64) / n
    X, Y = torch.meshgrid(x, x, indexing="ij")
    state["psi"] = amplitude * (0.5 + torch.cos(2.0 * math.pi * (X - 2.0 * Y) + 0.3))
    return state


CLEANING_SPEED = 0.75
"""``cleaning_speed`` of the physics preset, in ``sqrt(theta)``, which is 1 on D2Q16."""


def test_the_finite_volume_step_adds_the_decay_of_psi_and_the_work_of_the_pressure() -> (
    None
):
    """The sources are the decay of ``psi``, ``-c_h / (C_r L) psi`` (the box is one long
    and ``C_r = 1``), the energy that goes with it, ``-c_h psi^2 / c_h^2`` (the energy
    of ``psi`` is ``psi^2 / 2 c_h^2``): no Powell source, which a field with a
    divergence would show."""
    n = 8
    state = psi_state(n)
    x = torch.arange(n, dtype=torch.float64) / n
    X, Y = torch.meshgrid(x, x, indexing="ij")
    # a velocity with a divergence, so that the work of the pressure acts
    state["velocity"] = 0.03 * torch.stack(
        [torch.sin(2.0 * math.pi * X + 0.2), torch.sin(2.0 * math.pi * Y)]
    )
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (f"++case.discretization.spatial.grid=[{n},{n}]",), state
        )
        assert solver.physics is not None
        physical = solver.physics.physical_source(fields.observables, solver.gradient)
    assert physical is not None
    rates = physical.zeroth
    dx = 1.0 / n
    psi = state["psi"]
    decay = CLEANING_SPEED
    expected = {
        "psi": -decay * psi,
        "energy_density": -decay * psi * psi / CLEANING_SPEED**2,
    }
    assert set(rates) == set(expected)
    assert (
        float(vlbm_oracle.divergence(state["magnetic_field"]).abs().max()) > 0.05 * dx
    )
    for quantity, rate in expected.items():
        assert float(rate.abs().max()) > 1e-6, quantity
        torch.testing.assert_close(
            rates[quantity][0].reshape(rate.shape),
            rate,
            rtol=1e-12,
            atol=1e-13,
            msg=lambda m: f"{quantity}: {m}",
        )


@pytest.mark.parametrize(
    ("override", "speed", "damping"),
    [
        ((), CLEANING_SPEED, 1.0),
        (("++case.physics.parameters.cleaning_speed=0.5",), 0.5, 1.0),
    ]
    + [(("++case.physics.parameters.cleaning_damping=0.25",), CLEANING_SPEED, 0.25)],
    ids=["preset", "slower_waves", "faster_decay"],
)
@pytest.mark.parametrize(
    "case", [FINITE_VOLUME_CASE, SL_CASE], ids=["face_flux", "semi_lagrangian"]
)
def test_psi_decays_at_its_rate_and_takes_its_energy_with_it(
    case: str, override: tuple[str, ...], speed: float, damping: float
) -> None:
    """A uniform state is a fixed point of the fluxes, so ``psi`` follows the trapezoid
    rule of its decay, ``psi <- psi (1 - rate dt / 2) / (1 + rate dt / 2)`` a step, with
    ``rate = c_h / (C_r L)``, ``L`` the longest side of the domain (a box twice as long as
    it is wide). The populations hold the energy less half a step of its source (a start
    moves them by ``-dt/2 S`` and each step then adds ``dt S`` of the source at the state
    it began from, ``S = -rate psi^2 / c_h^2``), whatever the transport."""
    n_x, n_y = 8, 4
    ones = torch.ones(n_x, n_y, dtype=torch.float64)
    state = {
        "density": ones,
        "velocity": torch.zeros(2, n_x, n_y, dtype=torch.float64),
        "magnetic_field": torch.stack([0.03 * ones, 0.01 * ones]),
        "pressure": 0.004 * ones,
        "psi": 0.01 * ones,
    }
    rate = speed / damping
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (
                f"++case.discretization.spatial.grid=[{n_x},{n_y}]",
                "++case.discretization.spatial.length=[1.0,0.5]",
                *override,
            ),
            state,
            case,
        )
        psi, energy = 0.01, float(fields.dists["gt"].sum()) / (n_x * n_y)
        previous = 0.0
        for _ in range(4):
            fields, accepted = invoke_step(solver, fields)
            assert accepted
            dt = float(solver.step_policy.trial_dt)
            source = -rate * psi * psi / speed**2
            energy += source * (dt - 0.5 * (dt - previous))
            previous = dt
            psi *= (1.0 - 0.5 * dt * rate) / (1.0 + 0.5 * dt * rate)
    torch.testing.assert_close(
        fields.observables["psi"], torch.full_like(fields.observables["psi"], psi)
    )
    assert float(fields.dists["gt"].sum()) / (n_x * n_y) == pytest.approx(
        energy, rel=1e-12
    )
    assert psi < 0.0099


@pytest.mark.parametrize(
    "case", [FINITE_VOLUME_CASE, SL_CASE], ids=["face_flux", "semi_lagrangian"]
)
def test_the_cleaning_source_enters_a_finite_volume_step_by_its_rate(case: str) -> None:
    """
    The face fluxes telescope (and the departure read, a periodic shift, keeps the total
    of a node's population), so the total of each population changes in a step by
    exactly the source it was handed, ``dt`` times the sum of its rate over the cells,

    for the cleaning scalar and the energy, and nothing for the others; less the move of
    the half step the populations hold, ``(dt - dt_prev) / 2`` of it, from the step they
    were left at to this one's (a start has none: the second step is the first that
    does).
    """
    n = 12
    state = psi_state(n)
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (f"++case.discretization.spatial.grid=[{n},{n}]",), state, case
        )
        assert solver.physics is not None
        fields, accepted = invoke_step(solver, fields)
        assert accepted
        previous = float(solver.step_policy.trial_dt)
        physical = solver.physics.physical_source(fields.observables, solver.gradient)
        assert physical is not None
        rates = physical.zeroth
        parts = (*FINITE_VOLUME_LAYOUT, ("pt", None))
        before = [float(variable(fields.dists, *part).sum()) for part in parts]
        fields, accepted = invoke_step(solver, fields)
        assert accepted
        dt = float(solver.step_policy.trial_dt)
    quantity = {"gt": "energy_density", "pt": "psi"}
    for part, was in zip(parts, before, strict=True):
        label, _ = part
        drift = float(variable(fields.dists, *part).sum()) - was
        entered = (
            (dt - 0.5 * (dt - previous)) * float(rates[quantity[label]].sum())
            if label in quantity
            else 0.0
        )
        assert drift == pytest.approx(entered, rel=1e-6, abs=1e-13), part
    assert abs(dt * float(rates["psi"].sum())) > 1e-9


def test_a_source_of_a_zeroth_moment_is_the_population_of_the_nodes_weights() -> None:
    """The rate in the sum over the nodes and nothing in the first moment, on the
    population that carries each quantity named (a vector one a rate to each of its
    components), and no other population."""
    n = 6
    state = smooth_state(n)
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (f"++case.discretization.spatial.grid=[{n},{n}]",), state
        )
        kinetics = solver.kinetics
        populations = {label: fields.dists[label] for label in ("ft", "mt", "gt", "ht")}
        rate = 0.3 + torch.rand(1, 1, n, n, dtype=torch.float64)
        field = torch.cat([-rate, 2.0 * rate], dim=1)
        sources = kinetics.zeroth_sources(
            {"energy_density": rate, "magnetic_field": field}, populations
        )
        nodes = kinetics.population_velocities(
            fields.observables["velocity"], fields.observables["temperature"]
        )
    assert set(sources) == {"gt", "ht"}
    for label, expected in {"gt": rate, "ht": field}.items():
        source = sources[label]
        vector = label == "ht"
        node_axis = 2 if vector else 1
        torch.testing.assert_close(
            source.sum(dim=node_axis, keepdim=not vector), expected
        )
        for part in source.unbind(1) if vector else (source,):
            first = (part.unsqueeze(2) * nodes[label]).sum(dim=1)
            torch.testing.assert_close(
                first, torch.zeros_like(first), rtol=0.0, atol=1e-14
            )


def test_the_finite_volume_collision_takes_the_fraction_of_a_step_the_lattice_does() -> (
    None
):
    """
    ``tau = relaxation_excess dt``, whose trapezoid relaxes at ``1 / (1/2 + excess)``:

    the lattice collision of the same parameter. A face carries no clock, so the step's
    ``dt`` is the one the physics is given.
    """
    dt = 0.0123
    with torch.no_grad():
        fields, solver = finite_volume_fields((), smooth_state(32))
        probe = Fields.ephemeral(
            observables={
                name: fields.observables[name]
                for name in ("density", "velocity", "temperature", "pressure")
            }
        )
        solver.collision.viscous_time(probe, dt)
        a, b = collide_coefficients(
            step_rate(probe.mesoscopic[solver.collision.mass_time_key], dt)
        )
    torch.testing.assert_close(
        probe.mesoscopic[solver.collision.mass_time_key],
        torch.tensor(FINITE_VOLUME_EXCESS * dt, dtype=torch.float64),
    )
    torch.testing.assert_close(
        b,
        torch.tensor(1.0 / (0.5 + FINITE_VOLUME_EXCESS), dtype=torch.float64),
        rtol=1e-14,
        atol=0.0,
    )
    torch.testing.assert_close(a + b, torch.ones_like(b), rtol=0.0, atol=0.0)


def test_a_finite_volume_step_relaxes_by_the_fraction_of_its_own_length() -> None:
    """The collide of a trial is handed the trial's ``dt`` (the clock's is the last
    accepted step's), so a refused step retried at a lower CFL relaxes by the same
    fraction of itself."""
    with torch.no_grad():
        fields, solver = finite_volume_fields((), smooth_state(32))
        fields, accepted = invoke_step(solver, fields, max_dt=1e-4)
        assert accepted
    dt = solver.step_policy.trial_dt
    assert dt == pytest.approx(1e-4)
    torch.testing.assert_close(
        fields.mesoscopic[solver.collision.mass_time_key].reshape(-1)[0],
        torch.tensor(FINITE_VOLUME_EXCESS * dt, dtype=torch.float64),
    )


def finite_volume_wave_phase(
    *,
    perturb: dict[str, torch.Tensor],
    base: dict[str, float],
    watch: tuple[str, int],
    case: str = FINITE_VOLUME_CASE,
) -> tuple[float, float]:
    """
    The phase a linear wave on a uniform state has moved by ``t = 1/4`` of the box in
    the wave's own units, and ``k t`` converting it to a speed.

    A box 32 cells long and 8 wide, periodic, on the finite-volume solver.
    """
    n_x, n_y = 32, 8
    k = 2.0 * math.pi / n_x
    x = torch.arange(n_x, dtype=torch.float64)
    sine = torch.sin(k * x).view(n_x, 1).expand(n_x, n_y)
    ones = torch.ones(n_x, n_y, dtype=torch.float64)
    zeros = torch.zeros_like(ones)

    def channel(name: str) -> torch.Tensor:
        return perturb.get(name, zeros) * sine

    state = {
        "density": base["density"] * ones + channel("density"),
        "velocity": torch.stack([base["ux"] * ones + channel("u0"), channel("u1")]),
        "magnetic_field": torch.stack(
            [base["bx"] * ones + channel("b0"), channel("b1")]
        ),
        "pressure": base["pressure"] * ones + channel("pressure"),
    }
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (
                f"++case.discretization.spatial.grid=[{n_x},{n_y}]",
                f"++case.discretization.spatial.length=[1.0,{n_y / n_x}]",
            ),
            state,
            case,
        )
        elapsed = 0.0
        while elapsed < 0.25 * base["period_time"]:
            fields, accepted = invoke_step(solver, fields)
            assert accepted
            elapsed += solver.step_policy.trial_dt
    profile = fields.observables[watch[0]][0, watch[1], :, 0]
    return wave_phase(profile - profile.mean(), k), 2.0 * math.pi * elapsed


@pytest.mark.slow
def test_an_alfven_wave_travels_at_the_alfven_speed_on_the_finite_volume_solver() -> (
    None
):
    """The Walén relation again, on D2Q16 and the face fluxes of the fixed gauge, in a
    box of unit length (a quarter of the wave's period: ``t = 1 / 4 v``), to the 0.5 %
    that the face scheme's dispersion at 32 cells a wavelength leaves (it measures 0.19
    %)."""
    rho, b0, a = 1.0, 0.4, 1e-3
    speed = b0 / math.sqrt(rho)
    phase, kt = finite_volume_wave_phase(
        perturb={"u1": torch.tensor(a), "b1": torch.tensor(-a * math.sqrt(rho))},
        base={
            "density": rho,
            "ux": 0.0,
            "bx": b0,
            "pressure": 0.2,
            "period_time": 1.0 / speed,
        },
        watch=("velocity", 1),
    )
    assert phase / kt == pytest.approx(speed, rel=0.005)


@pytest.mark.slow
def test_a_sound_wave_travels_at_the_sound_speed_on_the_finite_volume_solver() -> None:
    rho, p, a = 1.0, 0.2, 1e-3
    c = math.sqrt(GAMMA * p / rho)
    phase, kt = finite_volume_wave_phase(
        perturb={
            "u0": torch.tensor(a),
            "density": torch.tensor(a * rho / c),
            "pressure": torch.tensor(a * c * rho),
        },
        base={
            "density": rho,
            "ux": 0.0,
            "bx": 0.0,
            "pressure": p,
            "period_time": 1.0 / c,
        },
        watch=("velocity", 0),
    )
    assert phase / kt == pytest.approx(c, rel=0.005)


def test_an_alfven_wave_travels_at_the_alfven_speed_on_the_semi_lagrangian_transport() -> (
    None
):
    """The Walén relation on the departure-point read of the fixed gauge: the vector
    populations move node by node, and the field and velocity are recovered from what
    arrives (the read keeps no frame)."""
    rho, b0, a = 1.0, 0.4, 1e-3
    speed = b0 / math.sqrt(rho)
    phase, kt = finite_volume_wave_phase(
        perturb={"u1": torch.tensor(a), "b1": torch.tensor(-a * math.sqrt(rho))},
        base={
            "density": rho,
            "ux": 0.0,
            "bx": b0,
            "pressure": 0.2,
            "period_time": 1.0 / speed,
        },
        watch=("velocity", 1),
        case=SL_CASE,
    )
    assert phase / kt == pytest.approx(speed, rel=0.005)


def test_a_sound_wave_travels_at_the_sound_speed_on_the_semi_lagrangian_transport() -> (
    None
):
    rho, p, a = 1.0, 0.2, 1e-3
    c = math.sqrt(GAMMA * p / rho)
    phase, kt = finite_volume_wave_phase(
        perturb={
            "u0": torch.tensor(a),
            "density": torch.tensor(a * rho / c),
            "pressure": torch.tensor(a * c * rho),
        },
        base={
            "density": rho,
            "ux": 0.0,
            "bx": 0.0,
            "pressure": p,
            "period_time": 1.0 / c,
        },
        watch=("velocity", 0),
        case=SL_CASE,
    )
    assert phase / kt == pytest.approx(c, rel=0.005)


@pytest.mark.parametrize(
    "read",
    [
        ("++case.solver.transport.reconstruction=parabolic3",),
        (
            "++case.solver.transport.reconstruction=parabolic3",
            "++case.solver.transport.limiter=k3_tvd",
        ),
        (),
    ],
    ids=["k3", "k3_tvd", "mp5"],
)
def test_a_uniform_state_with_a_field_does_not_move_on_the_semi_lagrangian_transport(
    read: tuple[str, ...],
) -> None:
    """Every face carries what the cell behind it holds into the cell ahead, which holds
    the same, a vector population (each component limited by its own differences, when
    limited) as a scalar one."""
    n = 16
    ones = torch.ones(n, n, dtype=torch.float64)
    state = {
        "density": 1.3 * ones,
        "velocity": torch.stack([0.02 * ones, -0.01 * ones]),
        "magnetic_field": torch.stack([0.03 * ones, 0.01 * ones]),
        "pressure": 0.005 * ones,
    }
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (f"++case.discretization.spatial.grid=[{n},{n}]", *read), state, SL_CASE
        )
        for _ in range(5):
            fields, accepted = invoke_step(solver, fields)
            assert accepted
    for name, initial in state.items():
        torch.testing.assert_close(
            fields.observables[name][0],
            initial.expand_as(fields.observables[name][0]),
            rtol=0.0,
            atol=1e-12,
            msg=lambda m: f"{name}: {m}",
        )


def test_a_nonfinite_vector_population_marks_its_cell_and_the_failure_report_finds_it() -> (
    None
):
    """A refused trial names the cell that failed: the nodes and the components of a vector
    population lead the grid axes, so a cell is not the first axes of its tensor."""
    n = 8
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (f"++case.discretization.spatial.grid=[{n},{n}]",), smooth_state(n)
        )
        fields.dists["mt"][0, 1, 3, 2, 4] = float(
            "nan"
        )  # component 1, node 3, cell (2, 4)
        bad = solver.step_policy.bad_state_mask(fields)
        solver.diagnostics.reset_for_run(telemetry_enabled=True)
        solver.diagnostics.capture_step_failure_snapshot(
            fields=fields,
            mass_observable=solver.kinetics.populations.mass_observable,
            dist_labels=solver.kinetics.populations.labels,
            bad_mask=bad,
            floor=float(solver.numeric.floor),
            grid=solver.context.grid,
            device=solver.numeric.device,
            dtype=solver.numeric.dtype,
            dt=1e-3,
            cfl=0.25,
        )

    assert bad.shape == fields.observables["density"].shape
    assert int(bad.sum()) == 1
    assert bool(bad[0, 0, 2, 4])
    failure = solver.diagnostics.last_step_failure
    assert failure is not None
    assert failure.spatial_index == (2, 4)
    assert "populations_nonfinite" in failure.reason


def test_a_finite_volume_run_with_a_domain_face_is_refused() -> None:
    """A domain face's ghost cells are built from the density, velocity and temperature
    of a gas: not this physics' state."""
    faces = (
        "~case.boundary_conditions",
        "++case.boundary_conditions={x:{low:{type: neuman},high:{type: neuman}},"
        "y:{low:{type: neuman},high:{type: neuman}}}",
    )
    with pytest.raises(NotImplementedError, match="wall or domain-face"):
        build_solver(compose_case(FINITE_VOLUME_CASE, faces))


@pytest.mark.slow
def test_a_flow_uniform_in_z_on_the_finite_volume_solver_is_the_two_dimensional_run() -> (
    None
):
    """The z-marginal of D3Q64 is D2Q16: a state with ``u_z = B_z = 0`` uniform in ``z``
    steps as the plane does, whatever the number of components of the vector populations
    (2 or 3), and stays uniform in ``z``."""
    n, n_z, steps = 8, 4, 8
    state = smooth_state(n)
    zero = torch.zeros(1, n, n, dtype=torch.float64)

    def along_z(field: torch.Tensor) -> torch.Tensor:
        return field.unsqueeze(-1).expand(*field.shape, n_z)

    box = {
        "density": along_z(state["density"]),
        "pressure": along_z(state["pressure"]),
        "velocity": along_z(torch.cat([state["velocity"], zero])),
        "magnetic_field": along_z(torch.cat([state["magnetic_field"], zero])),
    }
    with torch.no_grad():
        plane, plane_solver = finite_volume_fields(
            (f"++case.discretization.spatial.grid=[{n},{n}]",), state
        )
        cube, cube_solver = finite_volume_fields(
            (
                f"case.discretization.spatial.grid=[{n},{n},{n_z}]",
                f"case.discretization.spatial.length=[1.0,1.0,{n_z / n}]",
                "case.lattice.type=D3Q64",
                "case.lattice.shifts=[0.0,0.0,0.0]",
                "++case.boundary_conditions.Periodic.axes=[x,y,z]",
            ),
            box,
        )
        for _ in range(steps):
            plane, accepted = invoke_step(plane_solver, plane)
            assert accepted
            cube, accepted = invoke_step(cube_solver, cube)
            assert accepted
    assert cube.dists["mt"].shape[1] == 3
    for name, channels in (
        ("density", slice(0, 1)),
        ("pressure", slice(0, 1)),
        ("velocity", slice(0, 2)),
        ("magnetic_field", slice(0, 2)),
    ):
        seen = cube.observables[name][:, channels]
        for z in range(n_z):
            torch.testing.assert_close(
                seen[..., z],
                plane.observables[name],
                rtol=0.0,
                atol=1e-13,
                msg=lambda m: f"{name}: {m}",
            )
    for name in ("velocity", "magnetic_field"):
        assert float(cube.observables[name][:, 2].abs().max()) < 1e-15


def test_the_physics_advances_the_cleaning_scalar_by_the_trapezoid_rule_of_its_decay() -> (
    None
):
    """``psi* = psi / (1 + part k)`` solves ``psi* = psi - part k psi*``, the decay at the
    state it reaches, and the energy takes the work of it, ``-part 2 k f psi*^2``."""
    n = 6
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (f"++case.discretization.spatial.grid=[{n},{n}]",), psi_state(n)
        )
    physics = solver.physics
    assert isinstance(physics, CompressibleMhd)
    parameters = physics.physics_parameters
    rate = parameters.cleaning_speed / (
        parameters.cleaning_damping * max(physics.context.grid.lengths)
    )
    psi = fields.observables["psi"]
    moments = {"psi": psi, "energy_density": 2.0 + 0.0 * psi}

    advanced = physics.advance_moments(moments, 0.3)

    torch.testing.assert_close(
        advanced["psi"], psi - 0.3 * rate * advanced["psi"], rtol=0.0, atol=1e-15
    )
    torch.testing.assert_close(
        advanced["energy_density"],
        2.0 - 0.3 * 2.0 * rate * parameters.psi_energy_factor * advanced["psi"] ** 2,
        rtol=0.0,
        atol=1e-15,
    )


@pytest.mark.parametrize(
    "centering", ["midpoint", "trapezoid", "trapezoid_corrector", "characteristic"]
)
def test_the_cleaning_decay_is_staged_at_the_start_of_the_step_alone(
    centering: Literal[
        "midpoint", "trapezoid", "trapezoid_corrector", "characteristic"
    ],
) -> None:
    """The centerings that stage the momentum and energy sources again, at another state
    or at the faces, do not stage the sources of other moments: they refuse."""
    n = 6
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (f"++case.discretization.spatial.grid=[{n},{n}]",), psi_state(n)
        )
        context = ForceBuildContext(
            dt=0.01,
            lattice_f=solver.kinetics.lattice_for(GradPopulationContract.F),
            lattice_g=solver.kinetics.lattice_for(GradPopulationContract.G),
            centering=centering,
        )

        with pytest.raises(NotImplementedError, match="other moments"):
            build_population_pack(solver, fields, {}, ctx=context, tau=None)


def test_the_cleaning_decay_is_staged_at_the_cells_and_averaged_to_the_faces() -> None:
    """The rates of ``psi`` and of its energy at the state the step starts from, on the
    cells, and the mean of the two cells at each face, as the other staged sources."""
    n = 8
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (f"++case.discretization.spatial.grid=[{n},{n}]",), psi_state(n)
        )
        prepare_trial_dt(solver, fields)
        assert solver.force_applicator.stage(fields)
        physical = solver.physics.physical_source(fields.observables, solver.gradient)
        cells = solver.work.require_scratch().grid_zeroth
        staged = face_staged_force(solver)

    assert physical is not None and cells is not None and staged is not None
    assert set(cells) == set(physical.zeroth) == set(staged.zeroth)
    for name, rate in physical.zeroth.items():
        torch.testing.assert_close(cells[name], rate)
        canonical = rate.movedim(2, -1)
        ghosted = torch.cat(
            [canonical[..., -1:], canonical, canonical[..., :1]], dim=-1
        )
        torch.testing.assert_close(
            staged.zeroth[name],
            0.5 * (ghosted[..., :-1] + ghosted[..., 1:]),
            atol=1e-14,
            rtol=0,
        )


def test_the_face_recovery_takes_the_quarter_step_of_the_cleaning_decay() -> None:
    """
    The interface's population is the bar variable plus ``(dt/4) S`` relaxed by the time
    of its own population (Eq.

    45): the source of ``psi`` and of its energy on the
    nodes' weights, at the time ``pt`` and ``gt`` relax by.
    """
    n = 6
    dt = 0.05
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (f"++case.discretization.spatial.grid=[{n},{n}]",), psi_state(n)
        )
        for label, equilibrium in solver.kinetics.equilibrium_populations(
            fields.observables
        ).items():
            fields.dists[label] = equilibrium
        rates = {
            "psi": 0.2 + 0.1 * torch.rand_like(fields.observables["psi"]),
            "energy_density": 0.1 * torch.rand_like(fields.observables["psi"]),
        }
        kinetics, collision = solver.kinetics, solver.collision
        without = recover_raw_average_frame(
            fields, dt, None, kinetics=kinetics, collision=collision
        )
        recovered = recover_raw_average_frame(
            fields,
            dt,
            StagedForce(dt=dt, zeroth=rates),
            kinetics=kinetics,
            collision=collision,
        )
        taus = collision.population_taus(fields, dt)
        sources = kinetics.zeroth_sources(rates, fields.dists)

    assert set(sources) == {"pt", "gt"}
    for label in without:
        if label not in sources:
            torch.testing.assert_close(recovered[label], without[label])
            continue
        a = recovery_coefficients(step_rate(taus[label], dt))[0]
        torch.testing.assert_close(
            recovered[label] - without[label],
            a * 0.25 * dt * sources[label],
            rtol=1e-10,
            atol=1e-14,
        )
        assert float((recovered[label] - without[label]).abs().max()) > 1e-9
