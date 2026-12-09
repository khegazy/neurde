# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/solver/lbm`: what the lattice must respect exactly in a rollout, and where it
does not.

**Discrete symmetries must hold to rounding.** The D2Q9 velocity set is invariant under
90-degree rotations and axis reflections, so a rotated initial condition must produce the
rotated rollout. This is the blind spot unit-system and gauge tests structurally cannot
cover: a swapped axis or a flipped sign appears identically in both legs of any
equivalence comparison and cancels (the same cancellation that let the vorticity divisor
stay wrong by a factor of gamma*R through every three-way test).

**Rotational isotropy of the viscosity needs the extended equilibrium away from theta_0.**
The transverse-wave viscosity along a lattice axis is accurate to ~0.2%, but along the
diagonal an equilibrium that does not carry the lattice's third-moment anomaly is off by a
factor that depends on the flow temperature:

    nu_diagonal / nu_axis - 1  =  (1 - 3T) / (2T)

(measured at T = 0.2 ... 0.45 to better than 1% before the extension of the compressible
physics: at T = 0.2, the temperature of the live 2D compressible cases, the diagonal
viscosity was off by 100%, and the error did not converge with resolution). It is the
transport-level consequence of ``c^3 = c`` on the nodes (``<c_x^4> = theta`` for these
product-form weights, Maxwell-Boltzmann ``3 theta^2`` only at theta = 1/3), and the
extension of the pressure tensor ([@Saadat2021, Eq. 28], ``CompressibleFluids.
anomaly_compensation``) cancels it: the compressible physics is isotropic at every
temperature.

Every test here is a sub-second rollout on a 16^2 to 32^2 grid.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch
from neurde.config.physics.compressible_fluids import CompressibleFluidsParameters
from neurde.simulation.access import kinetic_solver_of
from tests.support.cases import (
    CASE_SOD_SUBSONIC,
    CASE_TGV_RE50K,
    apply_periodic_box,
    compose_case,
    parameters_of,
)
from tests.support.solvers import (
    build_solver,
    fresh_solver_for,
    rollout_from_observables,
)

pytestmark = pytest.mark.usefixtures("float64_default")

N = 16
SYMMETRY_STEPS = 10

Transform = Callable[[torch.Tensor], torch.Tensor]


# --------------------------- discrete symmetries ----------------------------- #


def _asymmetric_state() -> tuple[torch.Tensor, torch.Tensor]:
    """
    A state with NO rotational or reflection symmetry of its own.

    Built with different mode numbers in x and y: a symmetric initial condition would
    satisfy the equivariance assertions trivially, whatever the solver did to it.
    """
    x = torch.arange(N, dtype=torch.float64)
    grid_x, grid_y = torch.meshgrid(x, x, indexing="ij")
    k = 2.0 * math.pi / N
    density = (
        1.0 + 0.01 * torch.sin(k * grid_x) * torch.cos(2.0 * k * grid_y)
    ).reshape(1, 1, N, N)
    velocity = torch.zeros(1, 2, N, N, dtype=torch.float64)
    velocity[0, 0] = 0.05 * torch.sin(k * grid_x) * torch.cos(k * grid_y)
    velocity[0, 1] = -0.05 * torch.cos(k * grid_x) * torch.sin(2.0 * k * grid_y)
    return density, velocity


def _rotate_scalar(field: torch.Tensor, quarter_turns: int = 1) -> torch.Tensor:
    return torch.rot90(field, quarter_turns, dims=(-2, -1))


def _rotate_vector(field: torch.Tensor, quarter_turns: int = 1) -> torch.Tensor:
    """
    Rotate a vector FIELD: rotate the grid and rotate the components.

    A 90-degree rotation maps ``(u_x, u_y) -> (-u_y, u_x)``. Rotating the grid without the
    components (or vice versa) is the classic mistake this test exists to catch, so the
    transform is written out explicitly.
    """
    out = torch.empty_like(field)
    rotated_x = _rotate_scalar(field[:, 0], quarter_turns)
    rotated_y = _rotate_scalar(field[:, 1], quarter_turns)
    if quarter_turns == 1:
        out[:, 0], out[:, 1] = -rotated_y, rotated_x
    elif quarter_turns == -1:
        out[:, 0], out[:, 1] = rotated_y, -rotated_x
    else:
        raise ValueError("only +-1 quarter turns are implemented")
    return out


def _reflect_scalar(field: torch.Tensor) -> torch.Tensor:
    return torch.flip(field, dims=(-2,))


def _reflect_vector(field: torch.Tensor) -> torch.Tensor:
    """Reflect across the x axis: flip the grid and negate ``u_x``."""
    out = torch.empty_like(field)
    out[:, 0] = -_reflect_scalar(field[:, 0])
    out[:, 1] = _reflect_scalar(field[:, 1])
    return out


def _rollout(density: torch.Tensor, velocity: torch.Tensor) -> dict[str, torch.Tensor]:
    """The weakly compressible physics rolled out from macroscopic fields."""
    solver = fresh_solver_for(
        CASE_TGV_RE50K,
        f"++case.discretization.spatial.grid=[{N},{N}]",
        f"++case.discretization.temporal.grid={SYMMETRY_STEPS}",
    )
    temperature = torch.full_like(
        density, kinetic_solver_of(solver).lattice.reference_temperature
    )
    observables = {"density": density, "velocity": velocity, "temperature": temperature}
    return rollout_from_observables(
        solver, observables, steps=SYMMETRY_STEPS, equilibrium_start=True
    )


def _relative_error(reference: torch.Tensor, transformed_back: torch.Tensor) -> float:
    scale = float(reference.abs().max())
    assert scale > 0.0
    return float((reference - transformed_back).abs().max()) / scale


@pytest.mark.parametrize(
    ("scalar", "vector", "inverse_scalar", "inverse_vector"),
    [
        pytest.param(
            _rotate_scalar,
            _rotate_vector,
            lambda f: _rotate_scalar(f, -1),
            lambda f: _rotate_vector(f, -1),
            id="quarter-turn",
        ),
        pytest.param(
            _reflect_scalar,
            _reflect_vector,
            _reflect_scalar,
            _reflect_vector,
            id="axis-reflection",
        ),
    ],
)
def test_rollout_is_equivariant_under_a_lattice_symmetry(
    scalar: Transform,
    vector: Transform,
    inverse_scalar: Transform,
    inverse_vector: Transform,
) -> None:
    """
    Transforming the initial condition transforms the whole rollout (a reflection also
    negates ``u_x``).

    Measured agreement ~6e-14 (quarter turn) and ~8e-13 (reflection) relative: the
    floating-point reduction-order floor, not bit-exact, because transforming the grid
    changes the order the lattice sums are accumulated in. The two are independent: a
    sign error in one axis' streaming direction can preserve rotation equivariance while
    breaking reflection.
    """
    density, velocity = _asymmetric_state()
    base = _rollout(density, velocity)

    transformed = _rollout(scalar(density), vector(velocity))

    density_error = _relative_error(
        base["density"], inverse_scalar(transformed["density"])
    )
    velocity_error = _relative_error(
        base["velocity"], inverse_vector(transformed["velocity"])
    )
    assert density_error < 1e-11 and velocity_error < 1e-11, (
        f"rollout is not equivariant (relative error density {density_error:.3e}, "
        f"velocity {velocity_error:.3e}): the D2Q9 velocity set is invariant under this "
        "transform, so an axis or sign is swapped in streaming, the equilibrium or a "
        "boundary, a defect that cancels in every unit-system and gauge comparison"
    )


# ----------------- directional transport (thermal anisotropy) ---------------- #

TAU_TARGET = 0.8
WAVE_AMPLITUDE = 0.01


def _measure_shear_viscosity(
    temperature: float,
    mode: tuple[int, int],
    *,
    n: int = 32,
    steps: int = 90,
    boost: float = 0.0,
) -> tuple[float, float]:
    """
    The transverse-wave viscosity for one wave direction: ``(measured, requested)``.

    The velocity is polarized PERPENDICULAR to the wave vector, which makes the mode pure
    shear (a diagonal wave with the velocity along a grid axis mixes in an acoustic
    component whose oscillation ruins the decay fit).

    ``boost`` adds a uniform velocity along x, putting the state in a moving frame. The wave
    then ADVECTS, so the amplitude is read from the mode's ``|FFT|`` magnitude rather than a
    sine projection: advection rotates the mode's phase while diffusion decays its
    magnitude, and a fixed-phase projection would alias the two together.
    """
    requested = (TAU_TARGET - 0.5) * temperature
    run_cfg = compose_case(CASE_SOD_SUBSONIC)
    apply_periodic_box(run_cfg, (n, n), steps=steps)
    parameters_of(
        run_cfg, CompressibleFluidsParameters
    ).dynamic_viscosity = requested  # rho = 1
    solver, _ = build_solver(run_cfg)

    x = torch.arange(n, dtype=torch.float64)
    grid_x, grid_y = torch.meshgrid(x, x, indexing="ij")
    k_x, k_y = 2.0 * math.pi * mode[0] / n, 2.0 * math.pi * mode[1] / n
    k_magnitude = math.hypot(k_x, k_y)
    e_x, e_y = -k_y / k_magnitude, k_x / k_magnitude  # perpendicular to k
    phase = k_x * grid_x + k_y * grid_y
    wave = WAVE_AMPLITUDE * torch.sin(phase)
    velocity = torch.zeros(1, 2, n, n, dtype=torch.float64)
    velocity[0, 0] = e_x * wave + boost
    velocity[0, 1] = e_y * wave
    observables = {
        "density": torch.ones(1, 1, n, n, dtype=torch.float64),
        "velocity": velocity,
        "temperature": temperature * torch.ones(1, 1, n, n, dtype=torch.float64),
    }

    results = rollout_from_observables(
        solver, observables, steps=steps, equilibrium_start=True
    )

    field = results["velocity"][0]
    basis = torch.sin(phase)
    normalization = (basis * basis).sum()

    def amplitude(step: int) -> float:
        transverse = e_x * field[0, step - 1] + e_y * field[1, step - 1]
        if boost:
            profile = transverse.mean(dim=-1)
            return float(torch.fft.rfft(profile).abs()[mode[0]])
        return float((transverse * basis).sum() / normalization)

    first, last = 30, steps
    decay = amplitude(last) / amplitude(first)
    assert decay > 0.0, "the mode changed sign: this is not a pure shear wave"
    return -math.log(decay) / (k_magnitude**2 * (last - first)), requested


def test_axis_aligned_shear_viscosity_is_isotropic_between_x_and_y() -> None:
    """
    The x and y axes are exactly equivalent on D2Q9, so the measured viscosity agrees
    between them: this one IS a strict symmetry (identical to 6 significant figures at
    T = 0.35, each within 0.21% of the requested value).
    """
    along_x, requested = _measure_shear_viscosity(0.35, (1, 0))
    along_y, _ = _measure_shear_viscosity(0.35, (0, 1))

    assert along_x == pytest.approx(along_y, rel=1e-6), (
        "the two lattice axes gave different viscosities: the velocity set is symmetric "
        "between them, so this is an axis-handling bug"
    )
    assert along_x == pytest.approx(requested, rel=0.02)


@pytest.mark.parametrize("temperature", [0.2, 0.25, 0.40])
def test_diagonal_shear_viscosity_is_isotropic_away_from_the_reference_temperature(
    temperature: float,
) -> None:
    """
    Diagonal and axial transport agree at any temperature, not only at theta_0.

    D2Q9's product-form thermal weights have ``<c_x^4> = theta`` rather than the
    Maxwell-Boltzmann ``3 theta^2``, which alone would make the diagonal viscosity
    ``(1 - 3T) / (2T)`` off (-25% at T = 0.25, -50% at T = 0.2; it did not shrink with
    resolution). The extended pressure tensor of the compressible physics compensates the
    lattice's third-moment anomaly, and what is left is the 0.2% of the axis.
    """
    along_axis, _ = _measure_shear_viscosity(temperature, (1, 0))
    along_diagonal, _ = _measure_shear_viscosity(temperature, (1, 1))

    assert abs(along_diagonal / along_axis - 1.0) < 1e-2


def test_diagonal_shear_viscosity_is_isotropic_at_the_reference_temperature() -> None:
    """At T = theta_0 the lattice has no anomaly at rest and the physics is isotropic to
    0.1%."""
    along_axis, _ = _measure_shear_viscosity(1.0 / 3.0, (1, 0))
    along_diagonal, _ = _measure_shear_viscosity(1.0 / 3.0, (1, 1))

    assert abs(along_diagonal / along_axis - 1.0) < 5e-3


# --------------------------- Galilean invariance ----------------------------- #


@pytest.mark.parametrize("boost", [0.0, 0.05, 0.10])
def test_shear_viscosity_is_galilean_invariant(boost: float) -> None:
    """
    Boosting the whole state into a moving frame does not change the measured viscosity.

    Transport is a property of the fluid, not of the observer: a uniform velocity may
    advect the wave but cannot change how fast it decays. A second-order-truncated
    equilibrium has a known O(u^3) Galilean defect, so this is a real physical test, but
    at theta_0 and these Mach numbers it holds up (measured nu = 0.100207 / 0.100204 /
    0.100198 at boost = 0.00 / 0.05 / 0.10, invariant to ~1e-4 and each within 0.21% of
    0.1). Run at T = theta_0, where the third-moment anomaly of the lattice vanishes at
    rest, so it cannot confound a frame effect with a direction effect.
    """
    measured, requested = _measure_shear_viscosity(1.0 / 3.0, (1, 0), boost=boost)

    assert measured == pytest.approx(requested, rel=0.01), (
        f"boost={boost}: measured nu {measured:.6g} vs requested {requested:.6g}"
    )
