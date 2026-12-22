# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The shock viscosity of the lattice step (``case.subgrid.shock``): the time a
flow sensor adds to the collision's relaxation time, ``tau + mu* / p``.

A sensor is zero where the flow is smooth, fires at the discontinuity or the compression
it is for, and acts through the time scale, so every collision takes it.
"""

from __future__ import annotations

import pytest
import torch
from neurde.config.components.subgrid import SubgridConfig
from neurde.fields import Fields
from neurde.obstacles.case_obstacles import NO_OBSTACLES
from neurde.solver.lbm.subgrid.shock import ShockViscosity
from neurde.subgrid.sensors import pressure_curvature
from tests.support.cases import compose_case
from tests.support.contexts import CPU64
from tests.support.lbm import lbm_solver
from tests.support.sensor_fields import DTYPE, OPEN, TAU, N, carrier, field, step_in_x
from tests.support.solvers import (
    build_solver,
    fresh_solver_for,
    rollout_from_case_initialize,
)

COMPRESSIBLE = "testing/minimal_compressible"


def sensor(kind: str, **parameters: float) -> ShockViscosity:
    """The closure of sensor *kind* on a box with open faces, dividing by the recorded
    pressure (a gas's equation of state)."""
    config = SubgridConfig.model_validate({"shock": {"type": kind, **parameters}}).shock
    assert config is not None
    closure = ShockViscosity(
        config,
        CPU64,
        dimension=2,
        mass_observable="density",
        pressure=lambda observables: observables["pressure"],
    )
    closure.require_domain(
        periodic_axes=frozenset(), obstacles=NO_OBSTACLES, decomposed=False
    )
    return closure


def relaxed(closure: ShockViscosity, fields: Fields) -> torch.Tensor:
    """The time the collision relaxes at: the physical one and what the sensor adds."""
    return closure(fields, dist_label="F", time_scale=fields.mesoscopic["time_scale"])


def compression() -> torch.Tensor:
    """A velocity that falls across the middle: a compression, ``(1, 2, N, N)``."""
    x = torch.arange(N, dtype=DTYPE)[:, None].expand(N, N)
    ramp = torch.where(
        (x >= 3) & (x <= 4), -0.1 * (x - 3), torch.where(x > 4, -0.1, 0.0)
    )
    return torch.stack([ramp, torch.zeros_like(ramp)])[None]


def test_the_pressure_sensor_adds_its_viscosity_over_pressure_to_the_time() -> None:
    closure = sensor("pressure_sensor", coefficient=2.0)
    pressure = step_in_x(1.0, 3.0)
    fields = carrier(pressure, density=1.5)

    time = relaxed(closure, fields)

    added = 2.0 * 1.5 * pressure_curvature(pressure, OPEN) / pressure
    assert torch.allclose(time, TAU + added)
    assert fields.mesoscopic["shock_time_scale"].max() > 0


def test_the_pressure_sensor_leaves_a_smooth_field_at_the_physical_time() -> None:
    closure = sensor("pressure_sensor", coefficient=2.0)
    fields = carrier(field(torch.full((N, N), 2.0)))

    time = relaxed(closure, fields)

    assert torch.allclose(time, torch.full_like(time, TAU))


def test_the_ducros_sensor_fires_in_a_compression_and_not_in_an_expansion() -> None:
    closure = sensor("ducros_sensor", coefficient=2.0)
    pressure = field(torch.ones(N, N))

    compressed = carrier(pressure, compression())
    expanded = carrier(pressure, -compression())
    relaxed(closure, compressed)
    relaxed(closure, expanded)

    assert compressed.mesoscopic["shock_time_scale"].max() > 0
    assert expanded.mesoscopic["shock_time_scale"].max() == 0


def test_the_ducros_sensor_is_off_in_a_pure_rotation_that_compresses_nothing() -> None:
    closure = sensor("ducros_sensor", coefficient=2.0)
    y, x = torch.meshgrid(torch.arange(N), torch.arange(N), indexing="ij")
    velocity = torch.stack([-0.05 * x.to(DTYPE), 0.05 * y.to(DTYPE)])[None]
    fields = carrier(field(torch.ones(N, N)), velocity)

    relaxed(closure, fields)

    assert fields.mesoscopic["shock_time_scale"].abs().max() < 1e-12


def test_the_ducros_switch_turns_the_viscosity_down_where_the_flow_rotates() -> None:
    """The same compression with a shear added is damped by ``theta^2 / (theta^2 + a
    w^2)``."""
    closure = sensor("ducros_sensor", coefficient=2.0)
    y = torch.arange(N, dtype=DTYPE)[None, :].expand(N, N)
    pressure = field(torch.ones(N, N))
    shear = torch.stack([0.2 * y, torch.zeros_like(y)])[None]

    plain = carrier(pressure, compression())
    sheared = carrier(pressure, compression() + shear)
    relaxed(closure, plain)
    relaxed(closure, sheared)

    assert sheared.mesoscopic["shock_time_scale"].max() < (
        0.5 * plain.mesoscopic["shock_time_scale"].max()
    )


def test_a_sensor_reads_a_cells_neighbours_so_a_decomposed_domain_is_refused() -> None:
    closure = sensor("pressure_sensor", coefficient=1.0)

    with pytest.raises(NotImplementedError, match="decomposed domain"):
        closure.require_domain(
            periodic_axes=frozenset(), obstacles=NO_OBSTACLES, decomposed=True
        )


@pytest.mark.parametrize(
    ("boundary", "wraps"),
    [
        ("{Periodic: {axes: [x, y]}}", (True, True)),
        (
            "{Periodic: {axes: [y]}, x: {low: {type: neuman}, high: {type: neuman}}}",
            (False, True),
        ),
    ],
    ids=("periodic box", "open in x"),
)
def test_the_solver_tells_a_sensor_which_axes_of_the_box_wrap(
    boundary: str, wraps: tuple[bool, bool]
) -> None:
    solver = fresh_solver_for(
        COMPRESSIBLE,
        "case.discretization.spatial.grid=[16,16]",
        "+subgrid/shock@case.subgrid.shock=pressure_sensor",
        "~case.boundary_conditions",
        f"+case.boundary_conditions={boundary}",
    )

    shock = lbm_solver(solver).subgrid.shock
    assert shock is not None
    assert shock.periodic == wraps


def test_a_sensor_acts_through_the_time_scale_so_bgk_and_a_scale_of_two_relax_alike() -> (
    None
):
    """The entropic collision at ``alpha = 2`` is BGK: a sensor that adds to the time
    scale reaches both, and the stabilizer has nothing to do with it."""
    sensor_block = "+case.subgrid.shock={type: pressure_sensor, coefficient: 20.0}"
    grid = "case.discretization.spatial.grid=[16,16]"
    steps = "++case.discretization.temporal.grid=20"
    pulse = "++case.initial_conditions.density_pulse.amplitude=0.3"
    runs = []
    for overrides in (
        ("collision@case.collision=bgk/bgk",),
        # The case's piecewise entropic collision, held at alpha = 2 in every cell: an
        # entropic block names a method, and one band of scale 2 that every cell is
        # below is the method that leaves alpha at 2.
        ("++case.collision.tolerances=[1.0e30]", "++case.collision.scales=[2.0]"),
    ):
        run_cfg = compose_case(
            COMPRESSIBLE, [grid, steps, pulse, sensor_block, *overrides]
        )
        solver, discretization = build_solver(run_cfg)
        added: list[torch.Tensor] = []
        shock = lbm_solver(solver).subgrid.shock
        assert shock is not None
        shock.register_forward_hook(
            lambda _module, args, _output, added=added: added.append(
                args[0].mesoscopic["shock_time_scale"].amax()
            )
        )
        populations, _ = rollout_from_case_initialize(
            solver, run_cfg, discretization, steps=12
        )
        assert max(added) > 1e-3
        runs.append(populations["F"])

    torch.testing.assert_close(runs[0], runs[1], rtol=1e-12, atol=1e-12)


def test_a_gas_relaxes_its_heat_flux_with_the_viscous_time_a_sensor_raised() -> None:
    """Both populations of a gas relax at the one viscous time, so both take what the
    sensor adds, and the Prandtl share of the heat flux follows."""
    overrides = [
        "++case.initial_conditions.density_pulse.amplitude=0.3",
        "case.discretization.spatial.grid=[16,16]",
        "++case.discretization.temporal.grid=20",
    ]
    times = {}
    for name, extra in (
        ("plain", ()),
        (
            "sensor",
            ("+case.subgrid.shock={type: pressure_sensor, coefficient: 5.0}",),
        ),
    ):
        run_cfg = compose_case(COMPRESSIBLE, [*overrides, *extra])
        solver, discretization = build_solver(run_cfg)
        _, observables = rollout_from_case_initialize(
            solver, run_cfg, discretization, steps=12
        )
        times[name] = observables

    # The first step of both runs reads the same initial state: later ones diverge.
    added = times["sensor"]["shock_time_scale"][:, :, :1]
    assert added.max() > 1e-3
    for label in ("F", "G"):
        raised = (
            times["sensor"][f"viscous_time_{label}"][:, :, :1]
            - times["plain"][f"viscous_time_{label}"][:, :, :1]
        )
        torch.testing.assert_close(raised, added)


def test_the_magnetic_field_of_a_gas_keeps_its_resistivity_when_a_sensor_fires() -> (
    None
):
    """The gas's populations take the added viscous time and the magnetic field, which
    relaxes by its resistivity, does not: a sensor raises a viscosity."""
    overrides = [
        "case.discretization.spatial.grid=[16,16]",
        "++case.discretization.temporal.grid=20",
    ]
    observed = {}
    for name, extra in (
        ("plain", ()),
        (
            "sensor",
            ("+case.subgrid.shock={type: pressure_sensor, coefficient: 2.0}",),
        ),
    ):
        run_cfg = compose_case("testing/minimal_compressible_mhd", [*overrides, *extra])
        solver, discretization = build_solver(run_cfg)
        _, observed[name] = rollout_from_case_initialize(
            solver, run_cfg, discretization, steps=3
        )

    assert observed["sensor"]["shock_time_scale"].max() > 1e-3
    assert torch.equal(
        observed["sensor"]["viscous_time_Gmag"],
        observed["plain"]["viscous_time_Gmag"],
    )
    for label in ("F", "Gmom", "G"):
        # The runs diverge once the sensor fires, but what it adds is never negative.
        raised = (
            observed["sensor"][f"viscous_time_{label}"]
            - observed["plain"][f"viscous_time_{label}"][0]
        )
        assert raised.min() > -1e-12, label
        assert raised.max() > 1e-3, label
