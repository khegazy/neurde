# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Shallow water on the finite-volume DUGKS
(`neurde/physics_schemes/shallow_water/physics.py`, the ``finite_volume`` population model): one
population held on the nodes of the Gauss-Hermite set, whose variance is one. The
temperature ``T = g h / 2`` is the hydrostatic pressure per unit depth, so the pressure
``g h^2 / 2`` is the one a gas has with ``R = 1``. The water is at home where ``T`` is
near one: gravity ``g = 2`` for a depth of one, ``g`` of the case (0.2) being a cold gas
for these nodes.

What is pinned, on the case's own strip with ``g = 2``: the model that the
finite-volume solver builds, the surface wave's frequency, Stoker's dam break, a wave
carried by a current, and the run written in SI against the same run in lattice units.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from neurde.fields import Fields
from neurde.initialization.loader import run_initialize
from neurde.solver.base import BaseSolver
from tests.support.cases import compose_case
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import build_finite_volume, solver_default_dtype
from tests.support.stoker import stoker_depth

CASE = "shallow_water/finite_volume_wave"
GRAVITY = 2.0
DEPTH = 1.0
STATED_GRAVITY = f"case.physics.parameters.gravity={GRAVITY}"
SLOW_FACE_FLUX = pytest.param("face_flux", marks=pytest.mark.slow)


def rollout(
    case: str, overrides: tuple[str, ...] = (), *, steps: int | None = None
) -> tuple[BaseSolver, Fields]:
    """*case* rolled out to the end time it states (or for *steps* accepted steps)."""
    run_cfg = compose_case(case, (STATED_GRAVITY, *overrides))
    solver = build_finite_volume(run_cfg)
    with torch.no_grad(), solver_default_dtype(solver):
        initial = run_initialize(
            finite_volume_solver(solver), run_cfg, run_cfg.case.discretization
        )
        fields = solver(
            initial.fields,
            population_corrector=initial.population_corrector,
            pred_length=steps,
            save_results=False,
        )
    return solver, fields


def strip(cells: int, end: float) -> tuple[str, ...]:
    """A periodic strip of *cells* by four, one unit a cell, run to time *end*."""
    return (
        f"case.discretization.spatial.grid=[{cells},4]",
        f"case.discretization.spatial.length=[{float(cells)},4.0]",
        f"case.discretization.temporal.length={end!r}",
    )


def fundamental(depth: np.ndarray) -> tuple[float, float]:
    """The ``(sin, cos)`` amplitudes of the longest mode of the surface over the still
    depth, from a profile along x of cell-centred samples."""
    cells = depth.shape[0]
    x = (np.arange(cells) + 0.5) / cells
    anomaly = depth - DEPTH
    return (
        float((anomaly * np.sin(2 * math.pi * x)).sum() * 2 / cells),
        float((anomaly * np.cos(2 * math.pi * x)).sum() * 2 / cells),
    )


def profile(fields: Fields) -> np.ndarray:
    return fields.observables["height"][0, 0].mean(dim=1).numpy()


def test_the_finite_volume_step_holds_the_depth_on_the_lattice_nodes(
    transport: tuple[str, ...],
) -> None:
    """The mass is the depth (``height``), held on the Gauss-Hermite set, and the
    temperature the step recovers is ``g h / 2``: it is in the equilibrium's second
    moment."""
    solver, fields = rollout(CASE, (*strip(16, 50.0), *transport), steps=5)
    kinetics = finite_volume_solver(solver).kinetics

    assert kinetics.populations.mass_observable == "height"
    assert not kinetics.populations.has_energy
    height = fields.observables["height"]
    torch.testing.assert_close(
        fields.observables["temperature"],
        0.5 * GRAVITY * height,
        rtol=1e-12,
        atol=0.0,
    )
    assert float(height.mean()) == pytest.approx(DEPTH, abs=1e-12)


def test_the_split_that_leaves_the_pressure_to_a_force_is_refused() -> None:
    """The LBM's Case A (a lattice reference pressure and a force for the rest) has no
    place in a finite-volume step, which carries the whole pressure in the populations."""
    with pytest.raises(ValueError, match="pressure_split: hydrostatic"):
        compose_case(CASE, ["case.physics.parameters.pressure_split=lattice"])


def test_a_physical_system_that_leaves_the_temperature_scale_to_chance_is_refused() -> (
    None
):
    """The temperature ``g h / 2`` is a speed squared, so a physical system states a
    temperature scale of ``L^2 / t^2``: the one the gas has pinned by its gas constant,
    and which a depth has no pinning law for."""
    for scales in (
        "{density: 1.0, length: 0.5, time: 2.0}",
        "{density: 1.0, temperature: 0.5, length: 0.5, time: 2.0}",
    ):
        with pytest.raises(ValueError, match="length\\^2 / time\\^2"):
            compose_case(
                CASE, [f"case.units={{system: SI, characteristic_scales: {scales}}}"]
            )


def test_an_energy_source_is_refused_for_water_that_has_no_gas_energy() -> None:
    """Its energy is not independent of ``h`` and ``u``: the build says so and names the
    physics to use."""
    with pytest.raises(ValueError, match="carry no gas energy") as refusal:
        compose_case(
            CASE, ["+case.physics.forcing_term={type: uniform_energy, rate: 0.01}"]
        )

    assert "ShallowWater" in str(refusal.value)
    assert "compressible_fluids" in str(refusal.value)


@pytest.mark.parametrize(
    "transport",
    [SLOW_FACE_FLUX, "semi_lagrangian"],
    indirect=True,
)
def test_a_surface_wave_oscillates_at_the_celerity_times_its_wavenumber(
    transport: tuple[str, ...],
) -> None:
    """A standing wave of 1% of the depth crosses zero at ``omega t = pi / 2``: the two
    runs either side of it give its time, and the frequency is ``sqrt(g h) 2 pi / L`` to
    0.5 %."""
    length = 64
    omega = math.sqrt(GRAVITY * DEPTH) * 2 * math.pi / length
    first, second = 9.5, 13.0
    before, after = (
        fundamental(profile(rollout(CASE, (*strip(length, end), *transport))[1]))[0]
        for end in (first, second)
    )

    crossing = first + (0.0 - before) * (second - first) / (after - before)

    assert before > 0.0 > after
    assert math.pi / (2.0 * crossing) == pytest.approx(omega, rel=5e-3)


@pytest.mark.parametrize(
    "transport",
    [SLOW_FACE_FLUX, "semi_lagrangian"],
    indirect=True,
)
def test_a_dam_break_is_stokers_solution_and_keeps_its_mass(
    transport: tuple[str, ...],
) -> None:
    """Depth 1.5 against 1: the plateau between the fan and the shock is Stoker's to
    1e-3, the depth is within 0.7 % of his on average over the strip the second dam's
    waves have not reached, the surface stays within 1 % of the two depths and the mass
    is the box's to roundoff."""
    cells, end = 128, 9.5
    _, fields = rollout(
        "shallow_water/finite_volume_dam", (*strip(cells, end), *transport)
    )
    depth = profile(fields)
    x = np.arange(cells) + 0.5
    time = float(fields.observables["time"].flatten()[0])
    exact = stoker_depth(x, time, g=GRAVITY, h_deep=1.5, h_shallow=1.0, x0=32.0)
    near = (x > 6) & (x < 70)
    plateau = stoker_depth(
        np.array([32.0 - 5.0]), time, g=GRAVITY, h_deep=1.5, h_shallow=1.0, x0=32.0
    )[0]

    assert depth[27] == pytest.approx(plateau, rel=1e-3)
    assert np.abs(depth - exact)[near].mean() < 7e-3
    assert depth.min() > 0.99 and depth.max() < 1.51
    assert float(depth.mean()) == pytest.approx(1.0 + 0.5 * 0.5, abs=1e-12)


def test_a_surface_wave_in_a_current_is_carried_by_it(
    transport: tuple[str, ...],
) -> None:
    """The standing wave is a pair of waves at ``u +- c``: in a current ``u`` their sum
    keeps the wave's shape and moves its phase by ``k u t`` (to 2 %), which the finite
    volume step gets from the velocity in the populations, not from a Galilean
    correction."""
    length, end, current = 64, 9.5, 0.1
    _, fields = rollout(
        CASE,
        (*strip(length, end), f"case.initial_conditions.u_bg={current}", *transport),
    )
    sine, cosine = fundamental(profile(fields))

    phase = math.atan2(-cosine, sine)

    assert phase == pytest.approx(current * (2 * math.pi / length) * end, rel=2e-2)


def test_the_run_in_physical_units_is_the_run_in_lattice_units(
    transport: tuple[str, ...],
) -> None:
    """The same wave written in SI (a depth in metres, ``g`` in m/s^2, a viscosity in
    m^2/s, a temperature scale ``L^2 / t^2`` that makes ``R = 1``) takes the same steps
    on the same numbers, and reads back in the case's units."""
    length_scale, time_scale = 0.5, 2.0
    grid = "case.discretization.spatial.grid=[32,4]"
    _, lattice = rollout(
        CASE,
        (
            grid,
            "case.discretization.spatial.length=[32.0,4.0]",
            "case.discretization.temporal.length=10.0",
            *transport,
        ),
    )
    solver, physical = rollout(
        CASE,
        (
            grid,
            f"case.discretization.spatial.length={[32.0 * length_scale, 4.0 * length_scale]}",
            f"case.discretization.temporal.length={10.0 * time_scale!r}",
            f"case.physics.parameters.gravity={GRAVITY * length_scale / time_scale**2!r}",
            f"case.physics.parameters.kinematic_viscosity={0.02 * length_scale**2 / time_scale!r}",
            f"case.physics.parameters.reference.height={DEPTH * length_scale!r}",
            f"case.initial_conditions.amplitude={0.01 * length_scale!r}",
            "case.units={system: SI, characteristic_scales: "
            f"{{density: 1.0, temperature: {length_scale**2 / time_scale**2!r}, "
            f"length: {length_scale!r}, time: {time_scale!r}}}}}",
            *transport,
        ),
    )

    for name in ("height", "velocity", "temperature", "time"):
        torch.testing.assert_close(
            physical.observables[name], lattice.observables[name], rtol=1e-9, atol=1e-12
        )
    torch.testing.assert_close(
        solver.value_in_case_units("height", physical.observables["height"]),
        lattice.observables["height"] * length_scale,
        rtol=1e-9,
        atol=1e-12,
    )


BUMP = "shallow_water/finite_volume_bump"


def bump_rollout(
    cells: int, end: float, *overrides: str
) -> tuple[Fields, torch.Tensor]:
    """The Gaussian bed bump over a ``cells`` square box 64 long, run to *end*, and the
    bed under it."""
    run_overrides = (
        f"case.discretization.spatial.grid=[{cells},{cells}]",
        "case.discretization.spatial.length=[64.0,64.0]",
        f"case.initial_conditions.bed_sigma={6.0 * cells / 64}",
        f"case.discretization.temporal.length={end!r}",
        *overrides,
    )
    run_cfg = compose_case(BUMP, (STATED_GRAVITY, *run_overrides))
    solver = build_finite_volume(run_cfg)
    with torch.no_grad(), solver_default_dtype(solver):
        initial = run_initialize(
            finite_volume_solver(solver), run_cfg, run_cfg.case.discretization
        )
        bed = initial.fields.observables["bed_height"].clone()
        fields = solver(
            initial.fields,
            population_corrector=initial.population_corrector,
            pred_length=None,
            save_results=False,
        )
    return fields, bed


@pytest.mark.parametrize(
    "transport",
    [SLOW_FACE_FLUX, "semi_lagrangian"],
    indirect=True,
)
def test_the_bed_is_a_force_of_the_physics_that_holds_a_still_lake_still(
    transport: tuple[str, ...],
) -> None:
    """Water whose surface is flat over a Gaussian bump (bed 0.2 in a depth of 1) is a
    steady state: ``g h grad(z_b)`` balances the pressure gradient. After a time of 40
    the residual motion is 2e-3 (0.15% of the celerity 1.4) and the surface moves by
    1.4e-3; the mass is the box's. The control, a flat depth over the same bed, which
    the force must set moving, is 30 times faster after only 10."""
    still, bed = bump_rollout(64, 40.0, *transport)
    flat_depth, _ = bump_rollout(
        64, 10.0, "case.initial_conditions.surface_amplitude=0.2", *transport
    )

    surface = still.observables["height"] + bed - DEPTH
    assert float(still.observables["velocity"].abs().max()) < 3e-3
    assert float(surface.abs().max()) < 2e-3
    assert float(still.observables["height"].mean()) == pytest.approx(
        float((DEPTH - bed).mean()), abs=1e-12
    )
    assert float(flat_depth.observables["velocity"].abs().max()) > 5e-3
