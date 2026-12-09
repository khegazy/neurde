# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The closures of the finite-volume step (`neurde/solver/finite_volume/subgrid/added.py`): the
viscous time a subgrid closure and a shock viscosity add to a cell, and the face's
mean of it.

The lattice step raises the relaxation time by ``nu_t / theta + mu* / p``; the finite-volume
step takes the same models over its cell spacings and its step, from the observables of the cells,
and relaxes a face at the mean of the two cells' added time (the bar-plus took the cell's).
Checked here from the formulas of the models, and by the one property a model in the solver's
units has to have: the same flow on cells ten times smaller, with the viscosity ten times
smaller, takes the same steps (the CFL step goes with the cell) and gives the same fields.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping

import pytest
import torch
from neurde.fields import Fields
from neurde.solver.base import BaseSolver
from neurde.solver.finite_volume.collision.collision import FiniteVolumeCollision
from neurde.solver.finite_volume.subgrid.added import AddedViscosity
from neurde.solver.finite_volume.transport.dugks.face_axis import FaceAxis
from neurde.solver.finite_volume.transport.dugks.face_pass import forcing
from neurde.solver.finite_volume.transport.dugks.face_pass.finalize import (
    recover_raw_average_frame,
)
from neurde.subgrid.eddy import GRADIENT_OPERATORS, register_gradient_operator
from tests.support.cases import compose_case
from tests.support.collision import (
    collision_carrier,
    collision_kinetics,
    collision_noise,
    collision_observables,
    collision_of,
)
from tests.support.fields import initial_fields, uniform_fields
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import (
    build_finite_volume,
    fresh_solver_for,
    solver_default_dtype,
)

WEAKLY = "testing/finite_volume_weakly_compressible_2d"
GAS_BOX = "testing/finite_volume_2d_uniform"
SOD = "sod/default"
N = 16
DTYPE = torch.float64
SEMI_LAGRANGIAN = (
    "~case.solver.transport",
    "++case.solver.transport={type: semi_lagrangian}",
)
TRANSPORTS = pytest.mark.parametrize(
    "transport", [(), SEMI_LAGRANGIAN], ids=("face flux", "semi-Lagrangian")
)


class ConstantClosures(AddedViscosity):
    """The same closures with the viscosities replaced by constants, so what a test
    reads is how the two are added and divided, not what they compute."""

    def __init__(self, base: AddedViscosity, eddy: float, shock: float) -> None:
        self.__dict__.update(base.__dict__)
        self.eddy_value, self.shock_value = eddy, shock

    def eddy_viscosity(self, velocity: torch.Tensor) -> torch.Tensor:
        return torch.full_like(velocity[:, :1], self.eddy_value)

    def shock_viscosity(
        self,
        observables: Mapping[str, torch.Tensor],
        pressure: torch.Tensor,
        dt: float | torch.Tensor,
    ) -> torch.Tensor:
        return torch.full_like(pressure, self.shock_value)


class ConstantTime(AddedViscosity):
    """The same run's closures with the time they add replaced by a constant."""

    def __init__(self, base: AddedViscosity, added: float) -> None:
        self.__dict__.update(base.__dict__)
        self.added = added

    def time(self, fields: Fields, dt: float | torch.Tensor) -> torch.Tensor:
        return torch.full_like(fields.observables["density"], self.added)


def collision_of_run(
    case: str, *overrides: str
) -> tuple[FiniteVolumeCollision, BaseSolver]:
    solver = fresh_solver_for(case, *overrides)
    solver = finite_volume_solver(solver)
    return solver.collision, solver


@pytest.mark.parametrize("width", (1.0, 0.5))
def test_vremans_added_time_in_a_solid_rotation_is_its_closed_form(
    width: float,
) -> None:
    """``u = w (-y, x)``: ``g = w [[0, -1], [1, 0]]``, ``G = g^T g = w^2 I``, ``B =
    w^4``, ``D = sqrt(B / tr G) = w / sqrt(2)``, so ``nu_t = C^2 dx^2 w / sqrt(2)`` and
    the time ``nu_t / T`` over the variance of the nodes."""
    rotation, constant = 0.01, 0.26
    spacing = width
    collision, solver = collision_of_run(
        WEAKLY,
        f"case.discretization.spatial.grid=[{N},{N}]",
        f"case.discretization.spatial.length=[{N * width},{N * width}]",
        "+subgrid/eddy@case.subgrid.eddy=vreman",
        f"++case.subgrid.eddy.constant={constant}",
    )
    with torch.no_grad(), solver_default_dtype(solver):
        fields = uniform_fields(solver)
        x = torch.arange(N, dtype=DTYPE) * spacing
        gx, gy = torch.meshgrid(x, x, indexing="ij")
        velocity = torch.stack([-rotation * gy, rotation * gx])[None]
        fields.observables["velocity"] = velocity
        added = collision.added_time(fields, 0.1)

    assert added is not None
    variance = float(finite_volume_solver(solver).lattice.reference_temperature)
    expected = constant**2 * spacing**2 * rotation / math.sqrt(2.0) / variance
    interior = added[0, 0, 2:-2, 2:-2]
    torch.testing.assert_close(
        interior, torch.full_like(interior, expected), rtol=1e-10, atol=0.0
    )
    collision.cell_viscous_time(fields, 0.1)
    torch.testing.assert_close(fields.mesoscopic["added_time"], added)


def test_sigma_is_refused_on_a_plane_where_it_is_zero_for_any_flow() -> None:
    with pytest.raises(ValueError, match="sigma is zero for any flow in 2 dimensions"):
        collision_of_run(WEAKLY, "+subgrid/eddy@case.subgrid.eddy=sigma")


def test_a_uniform_flow_gets_no_added_time_from_any_closure() -> None:
    for closure in ("wale", "vreman", "dynamic_gradient_smagorinsky"):
        collision, solver = collision_of_run(
            WEAKLY, f"+subgrid/eddy@case.subgrid.eddy={closure}"
        )
        with torch.no_grad(), solver_default_dtype(solver):
            added = collision.added_time(uniform_fields(solver), 0.1)

        assert added is not None
        assert float(added.abs().max()) == pytest.approx(0.0, abs=1e-12), closure


UNIT_OPERATOR = "unit_frequency_for_test"


def unit_frequency(gradient: torch.Tensor, numeric: object) -> torch.Tensor:
    """The operator of a project: ``D = 1`` everywhere."""
    del numeric
    return torch.ones_like(gradient[:, :1, 0])


@pytest.fixture
def unit_operator() -> Iterator[None]:
    """Register the project's operator for one test and take it away after."""
    register_gradient_operator(UNIT_OPERATOR)(unit_frequency)
    yield
    del GRADIENT_OPERATORS[UNIT_OPERATOR]


@pytest.mark.usefixtures("unit_operator")
def test_an_operator_of_a_project_adds_time_in_the_finite_volume_step() -> None:
    constant = 0.3
    collision, solver = collision_of_run(
        WEAKLY,
        f"case.discretization.spatial.grid=[{N},{N}]",
        f"case.discretization.spatial.length=[{N},{N}]",
        f"+case.subgrid.eddy={{type: {UNIT_OPERATOR}, constant: {constant}}}",
    )
    with torch.no_grad(), solver_default_dtype(solver):
        added = collision.added_time(uniform_fields(solver), 0.1)

    assert added is not None
    variance = float(finite_volume_solver(solver).lattice.reference_temperature)
    torch.testing.assert_close(
        added, torch.full_like(added, constant**2 / variance), rtol=1e-10, atol=0.0
    )


@pytest.mark.parametrize("step", (0.01, 0.02))
def test_the_pressure_sensor_adds_its_coefficient_a_cell_squared_a_step_over_the_pressure(
    step: float,
) -> None:
    """A step of pressure ``2 | 4``: at the cell beside it the sensor is the ratio ``|(2
    - 4 + 4) / (2 + 4 + 4)|`` over the stencil's ``3``, ``1/15`` whatever the pressure;
    the viscosity is ``rho s_c (dx^2 / dt)`` of it and the time that over the cell's ``p
    = 2``."""
    coefficient, cells = 0.4, 16
    collision, solver = collision_of_run(
        SOD,
        f"case.discretization.spatial.grid=[{cells}]",
        "case.discretization.spatial.length=[1.6]",
        "+subgrid/shock@case.subgrid.shock=pressure_sensor",
        f"++case.subgrid.shock.coefficient={coefficient}",
    )
    with torch.no_grad(), solver_default_dtype(solver):
        fields = uniform_fields(solver)
        gas = collision.kinetics.gas_constant
        pressure = torch.full((1, 1, cells), 2.0, dtype=DTYPE)
        pressure[..., cells // 2 :] = 4.0
        fields.observables["density"] = torch.ones_like(pressure)
        fields.observables["temperature"] = pressure / gas
        added = collision.added_time(fields, step)

    assert added is not None
    spacing = 0.1
    cell = cells // 2 - 1
    expected = coefficient * spacing**2 / step * (1.0 / 15.0) / 2.0
    assert float(added[0, 0, cell]) == pytest.approx(expected, rel=1e-12)
    assert float(added[0, 0, 2]) == pytest.approx(0.0, abs=1e-14)


def test_the_ducros_sensor_adds_time_in_a_compression_and_not_in_an_expansion() -> None:
    collision, solver = collision_of_run(
        SOD, "+subgrid/shock@case.subgrid.shock=ducros_sensor"
    )
    with torch.no_grad(), solver_default_dtype(solver):
        fields = uniform_fields(solver)
        velocity = fields.observables["velocity"]
        cells = torch.arange(velocity.shape[-1], dtype=velocity.dtype)
        ramp = 0.3 * torch.tanh((cells - velocity.shape[-1] / 2) / 3.0)
        results = []
        for sign in (-1.0, 1.0):
            moving = torch.zeros_like(velocity)
            moving[:, 0] = sign * ramp
            fields.observables["velocity"] = moving
            results.append(collision.added_time(fields, 0.1))

    compression, expansion = results
    assert compression is not None and expansion is not None
    assert float(compression.max()) > 1e-6
    assert float(expansion.max()) == pytest.approx(0.0, abs=1e-14)


@TRANSPORTS
def test_the_same_flow_on_cells_a_tenth_the_size_takes_the_same_steps_with_every_closure(
    transport: tuple[str, ...],
) -> None:
    """
    A model in the solver's units is a model of the flow: the cell, the step and the
    viscosity all scale, and so do the filter width and the added time.

    Without a closure the premise holds to the bit; with one it holds to roundoff only
    if the closure takes the cell and the step as it should.
    """
    errors = {}
    for closure in (
        None,
        "wale",
        "vreman",
        "dynamic_gradient_smagorinsky",
    ):
        fields = [
            weakly_vortex_after(width, closure, transport) for width in (1.0, 0.1)
        ]
        errors[closure] = float((fields[0] - fields[1]).abs().max())
        assert float(fields[0].abs().max()) > 1e-2

    assert all(error < 1e-13 for error in errors.values()), errors


def weakly_vortex_after(
    width: float, closure: str | None, transport: tuple[str, ...]
) -> torch.Tensor:
    """The velocity after 12 steps of a two-mode vortex on ``N x N`` cells of *width*,
    at the case's Reynolds number, which is measured on the domain (``nu`` goes with the
    cell)."""
    overrides = [
        f"case.discretization.spatial.grid=[{N},{N}]",
        f"case.discretization.spatial.length=[{N * width},{N * width}]",
        *transport,
        *(() if closure is None else (f"+subgrid/eddy@case.subgrid.eddy={closure}",)),
    ]
    run_cfg = compose_case(WEAKLY, overrides)
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    axis = torch.arange(N, dtype=DTYPE)
    gx, gy = torch.meshgrid(axis, axis, indexing="ij")
    k = 2.0 * math.pi / N
    velocity = (
        0.05
        * torch.stack(
            [
                torch.sin(k * gx) * torch.cos(2 * k * gy + 0.3),
                -0.5 * torch.cos(k * gx) * torch.sin(2 * k * gy),
            ]
        )[None]
    )
    with torch.no_grad(), solver_default_dtype(solver):
        initial_fields(run_cfg, solver)
        shape = (1, 1, N, N)
        fields = solver.initialize_from_primitives(
            {
                "density": torch.ones(shape, dtype=DTYPE),
                "velocity": velocity,
                "temperature": torch.full(
                    shape, solver.lattice.reference_temperature, dtype=DTYPE
                ),
            }
        )
        return solver(fields, pred_length=12, save_results=False).observables[
            "velocity"
        ]


@TRANSPORTS
@pytest.mark.parametrize("sensor", ("pressure_sensor", "ducros_sensor"))
def test_the_same_tube_on_cells_a_tenth_the_size_takes_the_same_steps_with_a_shock_viscosity(
    sensor: str, transport: tuple[str, ...]
) -> None:
    """
    The pressure sensor's coefficient is a diffusion number per step (its viscosity goes
    as ``dx^2 / dt``, so as the cell) and the Ducros one's takes ``dx^(r + 2)``:

    both scale like the viscosity, and the tube is the same. The tubes start on the
    equilibrium: the consistent start stops at a tolerance, so two tubes that differ by
    roundoff can stop one step apart and differ by that tolerance.
    """
    densities = []
    for width in (1.0, 0.1):
        run_cfg = compose_case(
            SOD,
            [
                "case.discretization.spatial.grid=[64]",
                f"case.discretization.spatial.length=[{width}]",
                f"case.physics.parameters.dynamic_viscosity={1e-3 * width}",
                f"+subgrid/shock@case.subgrid.shock={sensor}",
                *transport,
            ],
        )
        solver = build_finite_volume(run_cfg)
        with torch.no_grad(), solver_default_dtype(solver):
            out = solver(
                initial_fields(run_cfg, solver, equilibrium=True),
                pred_length=25,
                save_results=False,
            )
        densities.append(out.observables["density"])
        assert float(out.mesoscopic["viscous_time_ft"].max()) > 0.0

    assert float((densities[0] - densities[1]).abs().max()) < 1e-12


def test_a_sensor_makes_the_tube_relax_slower_where_it_fires() -> None:
    """The recorded viscous time of the mass population is the physics' plus the
    sensor's, and the sensor is zero where the pressure is flat."""
    times = []
    for extra in ((), ("+subgrid/shock@case.subgrid.shock=pressure_sensor",)):
        run_cfg = compose_case(SOD, ["case.discretization.spatial.grid=[64]", *extra])
        solver = build_finite_volume(run_cfg)
        with torch.no_grad(), solver_default_dtype(solver):
            out = solver(
                initial_fields(run_cfg, solver), pred_length=10, save_results=False
            )
        times.append(out.mesoscopic["viscous_time_ft"][0, 0])

    assert float((times[1] - times[0]).min()) >= -1e-15
    assert float((times[1] - times[0]).max()) > 1e-3
    assert float((times[1] - times[0])[:4].abs().max()) < 1e-12


def pulse_in_a_periodic_box(sensor: str | None, shift: int) -> torch.Tensor:
    """The density after 12 steps of a compression pulse at rest on ``N x N`` cells of a
    periodic box, the pulse *shift* cells along both axes from the middle."""
    overrides = [f"case.discretization.spatial.grid=[{N},{N}]"]
    if sensor is not None:
        overrides += [
            f"+subgrid/shock@case.subgrid.shock={sensor}",
            "++case.subgrid.shock.coefficient=20.0",
        ]
    run_cfg = compose_case(GAS_BOX, overrides)
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    axis = torch.arange(N, dtype=DTYPE)
    gx, gy = torch.meshgrid(axis, axis, indexing="ij")
    centre = N / 2 + shift - 0.5
    wrapped = lambda grid: (grid - centre + N / 2) % N - N / 2  # noqa: E731
    density = 1.0 + 0.8 * torch.exp(-(wrapped(gx) ** 2 + wrapped(gy) ** 2) / 4.0)
    with torch.no_grad(), solver_default_dtype(solver):
        initial_fields(run_cfg, solver)
        fields = solver.initialize_from_primitives(
            {
                "density": density[None, None],
                "velocity": torch.zeros(1, 2, N, N, dtype=DTYPE),
                "temperature": torch.full(
                    (1, 1, N, N), solver.lattice.reference_temperature, dtype=DTYPE
                ),
            }
        )
        return solver(fields, pred_length=12, save_results=False).observables["density"]


@pytest.mark.parametrize("sensor", ("pressure_sensor", "ducros_sensor"))
def test_a_sensor_on_a_periodic_box_gives_the_same_run_for_a_pulse_across_the_seam(
    sensor: str,
) -> None:
    """A periodic box has no preferred cell: the run of the pulse moved across the seam is
    the run of the pulse in the middle, moved. (The control is the run with no sensor,
    which has this symmetry; the sensor must fire, or the test says nothing.)"""
    shift = 7
    middle = pulse_in_a_periodic_box(sensor, 0)
    across = pulse_in_a_periodic_box(sensor, shift)
    plain = pulse_in_a_periodic_box(None, 0)

    assert float((middle - plain).abs().max()) > 1e-3
    moved_back = torch.roll(across, (-shift, -shift), dims=(2, 3))
    assert float((middle - moved_back).abs().max()) < 1e-12


def test_a_closure_leaves_the_mass_of_a_periodic_box_to_roundoff() -> None:
    """Only the relaxation time changes: the collision and the fluxes keep what they keep."""
    run_cfg = compose_case(
        WEAKLY,
        [
            f"case.discretization.spatial.grid=[{N},{N}]",
            "+subgrid/eddy@case.subgrid.eddy=wale",
        ],
    )
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    axis = torch.arange(N, dtype=DTYPE)
    gx, gy = torch.meshgrid(axis, axis, indexing="ij")
    k = 2.0 * math.pi / N
    velocity = (
        0.05
        * torch.stack(
            [
                torch.sin(k * gx) * torch.cos(2 * k * gy),
                -torch.cos(k * gx) * torch.sin(k * gy),
            ]
        )[None]
    )
    with torch.no_grad(), solver_default_dtype(solver):
        initial_fields(run_cfg, solver)
        shape = (1, 1, N, N)
        fields = solver.initialize_from_primitives(
            {
                "density": torch.ones(shape, dtype=DTYPE),
                "velocity": velocity,
                "temperature": torch.full(
                    shape, solver.lattice.reference_temperature, dtype=DTYPE
                ),
            }
        )
        mass = float(fields.observables["density"].sum())
        out = solver(fields, pred_length=30, save_results=False)

    assert float(out.observables["density"].sum()) == pytest.approx(mass, rel=1e-12)


def test_a_face_relaxes_at_the_mean_of_its_two_cells_added_time() -> None:
    """The recovery inverts what the cells' bar-plus took, so the face takes the cells'
    time: the mean of the two, face-canonical, periodic."""
    run_cfg = compose_case(
        WEAKLY,
        [
            f"case.discretization.spatial.grid=[{N},{N}]",
            "+subgrid/eddy@case.subgrid.eddy=wale",
        ],
    )
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = initial_fields(run_cfg, solver)
        cells = 0.01 + torch.rand(
            1, 1, N, N, generator=torch.Generator().manual_seed(2), dtype=DTYPE
        )
        fields.mesoscopic["added_time"] = cells
        face_axis = FaceAxis.from_grid(
            solver.context.grid, normal_axis=0, velocity_dim=int(solver.lattice.D)
        )
        faces = forcing.face_added_time(
            face_axis, fields, solver.boundary, solver.kinetics
        )

    assert faces is not None
    canonical = cells.movedim(2, -1)
    wrapped = torch.cat([canonical[..., -1:], canonical, canonical[..., :1]], dim=-1)
    torch.testing.assert_close(faces, 0.5 * (wrapped[..., :-1] + wrapped[..., 1:]))


def test_a_run_without_a_closure_has_no_added_time_to_average() -> None:
    run_cfg = compose_case(WEAKLY, [f"case.discretization.spatial.grid=[{N},{N}]"])
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = initial_fields(run_cfg, solver)
        face_axis = FaceAxis.from_grid(
            solver.context.grid, normal_axis=0, velocity_dim=int(solver.lattice.D)
        )

        assert (
            forcing.face_added_time(face_axis, fields, solver.boundary, solver.kinetics)
            is None
        )


@pytest.mark.parametrize("added", (0.02, 0.3))
def test_the_face_recovery_takes_the_time_the_closures_added(added: float) -> None:
    """
    The inverse of Eq.

    (45) at ``tau + added`` for each population, the heat flux of
    the populations aside (Pr 1).
    """
    kinetics = collision_kinetics(1.0)
    collision = collision_of(kinetics)
    rho, T = collision_observables(kinetics)
    velocity = torch.zeros_like(rho).expand(1, 2, *rho.shape[2:])
    equilibria = kinetics.equilibrium_populations(
        {"density": rho, "velocity": velocity, "temperature": T}
    )
    bar = {
        label: eq + collision_noise(eq, 71 + i)
        for i, (label, eq) in enumerate(equilibria.items())
    }
    dt = 0.15
    extra = torch.full_like(rho, added)

    def recovered(time: torch.Tensor | None) -> tuple[dict[str, torch.Tensor], Fields]:
        face = collision_carrier(rho, T, dict(bar), velocity=velocity)
        raw = recover_raw_average_frame(
            face, dt, None, kinetics=kinetics, collision=collision, added=time
        )
        return raw, face

    plain, face_plain = recovered(None)
    closed, face_closed = recovered(extra)

    tau_plain = face_plain.mesoscopic[collision.mass_time_key]
    torch.testing.assert_close(
        face_closed.mesoscopic[collision.mass_time_key], tau_plain + added
    )
    eq = kinetics.equilibrium_populations(face_closed.observables)
    alpha = dt / (4.0 * (tau_plain + added))  # h / (2 tau), h = dt / 2 (Eq. 45)
    for label in bar:
        torch.testing.assert_close(
            closed[label],
            (bar[label] + alpha * eq[label]) / (1.0 + alpha),
            rtol=1e-12,
            atol=1e-14,
        )
        assert not torch.allclose(closed[label], plain[label])


def test_a_sensor_adds_its_viscosity_over_the_pressure_of_the_gas() -> None:
    """The time a sensor adds is ``mu* / p``, with ``p`` the pressure of the gas."""
    collision, solver = collision_of_run(
        SOD, "+subgrid/shock@case.subgrid.shock=pressure_sensor"
    )
    viscosity = collision.viscosity
    assert viscosity is not None
    shock = 0.2
    viscosity = ConstantClosures(viscosity, 0.0, shock)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = uniform_fields(solver)
        added = viscosity.time(fields, 0.1)
        pressure = solver.numeric.clamp_floor(
            collision.kinetics.physics.get_pressure(fields.observables)
        )

    torch.testing.assert_close(added, shock / pressure, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(
    ("transport", "centering"),
    [((), "explicit"), ((), "trapezoid"), (SEMI_LAGRANGIAN, "explicit")],
    ids=("face flux explicit", "face flux trapezoid", "semi-Lagrangian"),
)
def test_a_time_added_to_every_cell_is_the_viscosity_that_gives_that_time(
    transport: tuple[str, ...],
    centering: str,
) -> None:
    """
    Whatever the closure computes, the step relaxes at the physics' time plus it, in the
    cell's collide, the faces' recovery and the staged viscous stress of a force alike.

    A
    constant ``a`` from the closure and a viscosity raised by ``a`` (the isothermal
    physics' time is the viscosity over the node variance) are one run.
    """
    added = 0.02
    reynolds = 10.0
    forcing = (
        "+case.physics.forcing_term={type: linear, rate: 0.01, "
        f"force_centering: {centering}}}",
    )

    def rollout(re: float, closure: bool) -> tuple[torch.Tensor, torch.Tensor]:
        run_cfg = compose_case(
            WEAKLY,
            [
                f"case.discretization.spatial.grid=[{N},{N}]",
                f"case.physics.parameters.reynolds={re}",
                *transport,
                *forcing,
                *(("+subgrid/eddy@case.subgrid.eddy=wale",) if closure else ()),
            ],
        )
        solver = build_finite_volume(run_cfg)
        solver = finite_volume_solver(solver)
        if closure:
            assert solver.collision.viscosity is not None
            solver.collision.viscosity = ConstantTime(solver.collision.viscosity, added)
        axis = torch.arange(N, dtype=DTYPE)
        gx, gy = torch.meshgrid(axis, axis, indexing="ij")
        k = 2.0 * math.pi / N
        velocity = (
            0.05
            * torch.stack(
                [
                    torch.sin(k * gx) * torch.cos(2 * k * gy + 0.3),
                    -0.5 * torch.cos(k * gx) * torch.sin(2 * k * gy),
                ]
            )[None]
        )
        with torch.no_grad(), solver_default_dtype(solver):
            initial_fields(run_cfg, solver)
            shape = (1, 1, N, N)
            fields = solver.initialize_from_primitives(
                {
                    "density": torch.ones(shape, dtype=DTYPE),
                    "velocity": velocity,
                    "temperature": torch.full(
                        shape, solver.lattice.reference_temperature, dtype=DTYPE
                    ),
                }
            )
            out = solver(fields, pred_length=10, save_results=False)
            return (
                out.observables["velocity"],
                out.mesoscopic["viscous_time_ft"],
            )

    base_time = float(rollout(reynolds, False)[1].mean())
    raised = reynolds * base_time / (base_time + added)
    closed, closed_time = rollout(reynolds, True)
    viscous, viscous_time = rollout(raised, False)

    torch.testing.assert_close(
        closed_time,
        torch.broadcast_to(viscous_time, closed_time.shape),
        rtol=1e-12,
        atol=0.0,
    )
    assert float(closed_time.mean()) == pytest.approx(base_time + added, rel=1e-12)
    torch.testing.assert_close(closed, viscous, rtol=1e-10, atol=1e-13)


@pytest.mark.parametrize(
    "forcing",
    ["", *(f"force_centering: {c}" for c in ("explicit", "trapezoid", "midpoint"))],
    ids=("no force", "explicit", "trapezoid", "midpoint"),
)
def test_a_step_reads_the_closures_of_its_start_once(forcing: str) -> None:
    """The staging of a force reads them for the viscous stress of its momentum source,
    at the state the collide of the step then starts from, and the collide takes that
    reading, whatever number of packs the centering builds; without a force the collide
    reads them."""
    run_cfg = compose_case(
        WEAKLY,
        [
            f"case.discretization.spatial.grid=[{N},{N}]",
            "case.physics.parameters.reynolds=10.0",
            *(
                (f"+case.physics.forcing_term={{type: linear, rate: 0.01, {forcing}}}",)
                if forcing
                else ()
            ),
            "+subgrid/eddy@case.subgrid.eddy=wale",
        ],
    )
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    assert solver.collision.viscosity is not None
    reads = []

    class CountedClosures(AddedViscosity):
        def __init__(self, base: AddedViscosity) -> None:
            self.__dict__.update(base.__dict__)

        def time(self, fields: Fields, dt: float | torch.Tensor) -> torch.Tensor:
            reads.append(None)
            return super().time(fields, dt)

    solver.collision.viscosity = CountedClosures(solver.collision.viscosity)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = initial_fields(run_cfg, solver)
        reads.clear()
        out = solver(fields, pred_length=1, save_results=False)

    assert len(reads) == 1
    assert out.mesoscopic["added_time"].shape == out.mesoscopic["viscous_time_ft"].shape
