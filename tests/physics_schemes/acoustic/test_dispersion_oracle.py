# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The lattice's own plane waves, exactly: the linearized one-step operator of the acoustic
physics as an oracle (acoustic validation log, H0b).

Every other acoustic test compares the physics with the continuum it approximates, so its
error mixes three things: the lattice's dispersion and damping error, the Burnett-order gap
between BGK and the Kelvin-Voigt fluid (REF §1.3), and any defect. For a plane wave in a
uniform medium at rest, the first two have a closed form, the eigenvalue below; a run that
departs from it is a defect, not discretization.

The problem
-----------
D2Q9 holds nine populations ``f_i(x, t)`` on the nodes ``x`` of a periodic grid, with
velocities ``c_i`` (rest, four axes, four diagonals), weights ``w_i`` (4/9, 1/9, 1/36) and
reference temperature ``theta_0 = sum_i w_i c_ix^2 = 1/3``, the squared lattice sound speed
``c_s^2``. One step of the acoustic physics without sources is a BGK collision followed by
streaming:

    f_i(x + c_i, t + 1) = f_i(x, t) - (1/tau) [f_i(x, t) - f_i^eq(rho, u)(x, t)],   (1)

with ``rho = sum_i f_i``, ``rho u = sum_i c_i f_i``, and ``nu = theta_0 (tau - 1/2)``. The
polynomial equilibrium is ``w_i rho [1 + c_i.u/theta_0 + (c_i.u)^2/(2 theta_0^2) -
u.u/(2 theta_0)]``; the entropic one (the closure of `testing/minimal`) differs from it at
second order in ``u`` only.

Linearize about rest, ``f_i = w_i + f'_i`` with ``rho = 1 + rho'`` and ``u`` small. To first
order ``f_i^eq = w_i (rho + c_i . (rho u) / theta_0)``, so

    f^eq' = J f',    J_ij = w_i (1 + c_i . c_j / theta_0).                              (2)

A plane wave of wavevector ``k``, ``f'_i(x, t) = Re[G_i(t) exp(i k . x)]``, put into (1)
gives ``G_i(t+1) exp(i k . (x + c_i)) = [M G(t)]_i exp(i k . x)``, that is

    G(t + 1) = A(k) G(t),    A(k) = diag(exp(-i k . c_i)) M,
    M = (1 - 1/tau) I + J / tau.                                                     (3)

The eigenvalue problem
----------------------
A mode of the lattice is an eigenvector of ``A(k)``:

    A(k) v = lambda v,    lambda = exp(-i (omega - i gamma)),                         (4)

so the mode is ``Re[v exp(i (k . x - omega t)) exp(-gamma t)]``: it rings at ``omega =
-arg(lambda)`` and its amplitude decays at ``gamma = -ln|lambda|`` per step. ``A`` is 9 x 9,
so there are nine modes for every ``k``. At ``k = 0``, ``M`` keeps the three moments that
``J`` conserves (mass and two momenta, ``lambda = 1``) and multiplies the other six by
``1 - 1/tau``. For small ``k`` the three become two sound waves (``omega -> +- c_s |k|``,
``gamma -> nu |k|^2``; BGK's longitudinal viscosity is ``2 nu`` in two dimensions [@Xia2022, Eqs. 33-34]) and one shear wave (``omega = 0``, ``gamma -> nu
|k|^2``); the six "ghost" modes stay near ``|1 - 1/tau|``. The acoustic eigenvalue is the one
that carries the density of a density pulse at rest, ``G(0) = w``. This is the von Neumann
analysis of the lattice Boltzmann equation [@Lallemand2000].

The continuum it is checked against is the Kelvin-Voigt fluid of sound speed ``c_s`` and
longitudinal viscosity ``2 nu``: ``s^2 + 2 nu k^2 s + c_s^2 k^2 = 0``, so ``gamma_KV = nu
k^2`` and ``omega_KV = sqrt(c_s^2 k^2 - nu^2 k^4)``. Driven at a real frequency ``omega``, the
same fluid has the complex wavenumber ``kappa^2 = omega^2 / (c_s^2 - 2 i nu omega)``, and the
lattice the ``kappa`` with ``lambda(kappa d) = exp(-i omega)`` along a direction ``d``.

What is checked
---------------
1. The oracle itself: the three conserved and six relaxing modes at ``k = 0``, and its
   ``omega`` and ``gamma`` tending to the Kelvin-Voigt values at second order in ``k``.
2. The physics against the oracle, exactly: every population of a real run (neurde's
   `testing/minimal`, the acoustic physics) equals ``Re[A(k)^t G(0) exp(i k . x)]`` for
   twenty steps, at 0 and 45 degrees.
3. T2 of the acoustic validation log: the measured ``omega`` and ``gamma`` of a standing wave
   (`tests/support/acoustic_standing_wave.py`) at 0 and 45 degrees, 16 to 64 cells per
   wavelength, ``tau`` 0.505 and 0.8, for hundreds of steps: against the oracle's own
   standing wave read the same way, and against the eigenvalue up to the estimator's
   error.
4. T2: the dispersion the eigenvalue predicts accounts for the error of H2's
   point source against the exact field at 19 and 38 points per wavelength, within a
   factor of 2.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.special
import torch
from neurde.units.relaxation import viscous_time_of
from tests.support.acoustic_dispersion import (
    SOUND_SPEED,
    THETA_0,
    VELOCITIES,
    WEIGHTS,
    acoustic_eigenvalue,
    acoustic_mode,
    evolve,
    kelvin_voigt_mode,
    kelvin_voigt_wavenumber,
    one_step_operator,
    standing_wave_spiral,
    wavenumber_at,
)
from tests.support.acoustic_standing_wave import measure_spiral, standing_wave
from tests.support.acoustic_units import (
    compare,
    convergence_level,
    exact_pressure,
    measured_pressure,
)
from tests.support.cases import compose_case
from tests.support.physics import lattice
from tests.support.solvers import (
    build_solver,
    rollout_populations_and_observables,
)

TAUS = (0.505, 0.8)
"""The relaxation times of H0b: nearly inviscid (Q in the hundreds), and lossy."""

DIAGONAL = np.array([1.0, 1.0]) / math.sqrt(2.0)
"""The unit vector at 45 degrees, D2Q9's least isotropic direction [@Marie2009]."""


def wavevector(cells_per_wavelength: float, diagonal: bool) -> np.ndarray:
    """``k`` of a wave of *cells_per_wavelength* along x, or along the diagonal."""
    k = 2.0 * math.pi / cells_per_wavelength
    return k * (DIAGONAL if diagonal else np.array([1.0, 0.0]))


# ------------------------------------------------------------------ the oracle itself


@pytest.mark.parametrize("tau", TAUS)
def test_at_k_zero_three_moments_are_kept_and_six_relax_at_one_minus_one_over_tau(
    tau: float,
) -> None:
    eigenvalues = np.sort(np.linalg.eigvals(one_step_operator(np.zeros(2), tau)).real)

    assert eigenvalues[:6] == pytest.approx([1.0 - 1.0 / tau] * 6, abs=1e-12)
    assert eigenvalues[6:] == pytest.approx([1.0] * 3, abs=1e-12)


def test_neurdes_velocity_set_is_the_oracles() -> None:
    """The oracle writes D2Q9 out itself; neurde's set is the same nine pairs, in its own
    order."""
    neurde = lattice("D2Q9", use_static_weights=True)
    velocities = neurde.velocities.numpy()
    weights = neurde.static_weights.flatten().numpy()
    order = [int(np.flatnonzero((VELOCITIES == c).all(axis=1))[0]) for c in velocities]

    assert sorted(order) == list(range(9))
    assert weights == pytest.approx(WEIGHTS[order], abs=1e-15)
    assert neurde.reference_temperature == pytest.approx(THETA_0, abs=1e-15)


@pytest.mark.parametrize("diagonal", [False, True], ids=["0deg", "45deg"])
@pytest.mark.parametrize("tau", TAUS)
def test_the_oracle_tends_to_the_kelvin_voigt_fluid_at_second_order(
    tau: float, diagonal: bool
) -> None:
    """Each doubling of the cells per wavelength divides both relative errors by about
    4, until they are at roundoff."""

    def errors(cells_per_wavelength: float) -> tuple[float, float]:
        k = wavevector(cells_per_wavelength, diagonal)
        lattice_mode = acoustic_mode(k, tau)
        continuum = kelvin_voigt_mode(float(np.linalg.norm(k)), tau)
        return (
            lattice_mode.omega / continuum.omega - 1.0,
            lattice_mode.gamma / continuum.gamma - 1.0,
        )

    for coarse, fine in zip(errors(128.0), errors(256.0), strict=True):
        assert abs(fine) < 1e-4
        assert abs(fine) < 1e-8 or 3.5 < coarse / fine < 4.5


# ---------------------------------------------- the physics against the oracle, exactly

EXACT_AMPLITUDE = 1.0e-7
"""The density perturbation of the exact check: the equilibrium is quadratic in ``u``, so
the run departs from the linear oracle by about this much relative to the wave."""

EXACT_STEPS = 20


@pytest.mark.parametrize("diagonal", [False, True], ids=["0deg", "45deg"])
@pytest.mark.parametrize("tau", TAUS)
def test_every_population_of_a_run_is_the_oracles_for_twenty_steps(
    tau: float, diagonal: bool
) -> None:
    """
    A density wave at rest, ``G(0) = A w``, on a 16 x 16 periodic box of neurde's acoustic
    physics: after every step, each population at each node is ``w_i + Re[(A(k)^t G(0))_i
    exp(i k . x)]``, to the wave's own nonlinearity.
    """
    cells = 16
    mode = (1, 1) if diagonal else (1, 0)
    k = 2.0 * math.pi * np.array(mode, dtype=np.float64) / cells
    run_cfg = compose_case(
        "testing/minimal",
        [
            "~case.physics.forcing_term",
            f"case.discretization.spatial.grid=[{cells},{cells}]",
            f"case.discretization.temporal.grid={EXACT_STEPS}",
            f"++case.physics.parameters.kinematic_viscosity={viscous_time_of(tau) * THETA_0!r}",
        ],
    )
    solver, _ = build_solver(run_cfg)
    x = np.arange(cells)[:, None]
    y = np.arange(cells)[None, :]
    phase = k[0] * x + k[1] * y
    populations, _ = rollout_populations_and_observables(
        solver,
        {
            "density": torch.from_numpy(1.0 + EXACT_AMPLITUDE * np.cos(phase))[
                None, None
            ],
            "velocity": torch.zeros(1, 2, cells, cells, dtype=torch.float64),
            "temperature": torch.full(
                (1, 1, cells, cells), THETA_0, dtype=torch.float64
            ),
        },
        steps=EXACT_STEPS,
        equilibrium_start=True,
    )
    neurde = lattice("D2Q9", use_static_weights=True)
    velocities = neurde.velocities.numpy()
    weights = neurde.static_weights.flatten().numpy()
    amplitudes = evolve(
        k, tau, EXACT_AMPLITUDE * weights, EXACT_STEPS, velocities, weights
    )
    oracle = np.real(amplitudes[:, :, None, None] * np.exp(1j * phase)[None, None])
    run_perturbation = (
        populations["F"][0].numpy().transpose(1, 0, 2, 3) - weights[None, :, None, None]
    )

    worst = np.abs(run_perturbation - oracle).max() / EXACT_AMPLITUDE

    assert worst < 1e-5


# ------------------------------------------------ T2: standing waves, measured


def standing_wave_steps(cells_per_wavelength: float) -> int:
    """Fourteen periods of the wave, the first tenth of which the measurement skips."""
    return round(14 * cells_per_wavelength / SOUND_SPEED)


RUN_AGAINST_ORACLE = {"omega": 1e-8, "gamma": 5e-6}
"""
The run and the oracle's own trajectory, read by the same estimator, relative:

measured at most 2e-10 and 1e-6 (``gamma`` at ``tau = 0.505``, where the wave loses only
2-9 % of its amplitude in the run and the amplitude's own nonlinearity shows).
"""

ESTIMATOR_AGAINST_EIGENVALUE = {"omega": 2e-4, "gamma": 2e-2}
"""
The standing-wave estimator against the eigenvalue it estimates, relative: measured at
most 1.3e-4 (``omega``, ``tau = 0.8`` at 16 cells) and 1.5e-2 (``gamma``, ``tau =
0.505`` at 45 degrees and 16 cells).

Its end step overshoots the last whole turn by up to a step,
and the lattice's dispersion makes the spiral an ellipse, so the radius there is not the
start's phase's; T2's 1e-4 holds for ``omega`` up to that and not for ``gamma``. The
run is held to the oracle by `RUN_AGAINST_ORACLE` instead.
"""


@pytest.mark.parametrize(
    ("cells", "diagonal"),
    [
        pytest.param(16, False, id="0deg-16"),
        pytest.param(32, False, id="0deg-32"),
        pytest.param(64, False, id="0deg-64"),
        pytest.param(23, True, id="45deg-16.3"),
        pytest.param(45, True, id="45deg-31.8"),
        pytest.param(91, True, id="45deg-64.3"),
    ],
)
@pytest.mark.parametrize("tau", TAUS)
def test_a_standing_wave_rings_and_decays_at_the_oracles_eigenvalue(
    tau: float, cells: int, diagonal: bool
) -> None:
    """
    T2 over hundreds of steps: neurde's standing wave
    (`tests/support/acoustic_standing_wave.py`) and the oracle's own, ``A(k)^t w``, give
    the same ``omega`` and ``gamma`` when read the same way, and that reading is the
    eigenvalue's up to the estimator's own error. A 45-degree wave on ``cells`` x
    ``cells`` has ``cells / sqrt(2)`` cells per wavelength.
    """
    cells_per_wavelength = cells / math.sqrt(2.0) if diagonal else float(cells)
    k = wavevector(cells_per_wavelength, diagonal)
    steps = standing_wave_steps(cells_per_wavelength)
    eigenvalue = acoustic_mode(k, tau)
    oracle = measure_spiral(*standing_wave_spiral(k, tau, steps))

    wave = standing_wave(cells=cells, tau=tau, steps=steps, diagonal=diagonal)

    assert wave.omega == pytest.approx(oracle.omega, rel=RUN_AGAINST_ORACLE["omega"])
    assert wave.gamma == pytest.approx(oracle.gamma, rel=RUN_AGAINST_ORACLE["gamma"])
    assert wave.omega == pytest.approx(
        eigenvalue.omega, rel=ESTIMATOR_AGAINST_EIGENVALUE["omega"]
    )
    assert wave.gamma == pytest.approx(
        eigenvalue.gamma, rel=ESTIMATOR_AGAINST_EIGENVALUE["gamma"]
    )


# ------------------------------------- T2: the dispersion H2's error comes from

CARRIED_BAND = 4.0
"""How far above the Ricker's peak frequency `predicted_lattice_series` carries the
spectrum through the lattice, as a multiple of it."""


def predicted_lattice_series(
    exact: np.ndarray, offsets: np.ndarray, tau: float, peak_omega: float
) -> np.ndarray:
    """
    The exact receiver series *exact* ``(steps, receivers)`` carried through the
    lattice's dispersion instead of the continuum's.

    Each frequency ``omega`` of a receiver at offset ``r`` from the source, along ``d``, is
    multiplied by the ratio of the two fluids' 2-D Green's functions, ``H0(kappa_L r) /
    H0(kappa_KV r)``, with ``kappa_L`` the lattice's wavenumber along ``d`` (a point
    source in a uniform medium; the source's Gaussian and its near field are the exact
    series' own). Zero-padded fourfold so the pulse does not wrap. NumPy's ``rfft`` puts
    ``exp(+i omega t)`` on a frequency and the oracle ``exp(-i omega t)``, so the ratio is
    conjugated.

    Only frequencies up to `CARRIED_BAND` times the Ricker's angular peak *peak_omega*
    are carried; the pulse has none of its content above three times it (at 19 points per
    wavelength, the peak is 0.19 and 1e-3 of it is left at 0.6). Above, the spectrum is a
    floor of 1e-4 of the peak, the series' own truncation at the end of the window, which
    the run's series shares, and the lattice has no sound wave near its zone edge (from
    ``omega`` about 0.85 at 45 degrees): there the solve for ``kappa_L`` finds a growing
    root, which is refused. The energy left as it is is checked to be below 1e-5 of the
    total: it could move the predicted error by 0.6 % of the field at most.
    """
    steps = exact.shape[0]
    padded = 4 * steps
    spectrum = np.fft.rfft(exact, n=padded, axis=0)
    omegas = 2.0 * math.pi * np.fft.rfftfreq(padded)
    kept = (omegas > 0.0) & (omegas < CARRIED_BAND * peak_omega)
    left_out = np.sum(np.abs(spectrum[~kept]) ** 2) / np.sum(np.abs(spectrum) ** 2)
    assert left_out < 1e-5
    for j, offset in enumerate(offsets):
        distance = float(np.linalg.norm(offset))
        direction = offset / distance
        for index in np.flatnonzero(kept):
            omega = omegas[index]
            lattice_kappa = wavenumber_at(omega, direction, tau)
            assert lattice_kappa.imag >= 0.0
            continuum_kappa = kelvin_voigt_wavenumber(omega, tau)
            spectrum[index, j] *= np.conj(
                scipy.special.hankel1(0, lattice_kappa * distance)
                / scipy.special.hankel1(0, continuum_kappa * distance)
            )
    return np.fft.irfft(spectrum, n=padded, axis=0)[:steps]


H2_MEASURED = {1: 0.049, 2: 0.0115}
"""H2's error against the exact field at 19 and 38 points per wavelength, as measured in
`test_units_free_space.py` (`LEVEL_BUDGET`)."""

UNEXPLAINED = 0.5
"""How far the run may be from the predicted lattice series, as a fraction of its error
against the exact field: measured 0.34 and 0.33 (1.67 % and 0.38 % of the field, against
4.91 % and 1.15 %; predicted 4.66 % and 1.11 %). The dispersion carries the shape of the
error, not only its size; the rest is the source's representation and the point-source
Green's function the ratio assumes."""


@pytest.mark.slow
@pytest.mark.parametrize("refinement", [1, 2])
def test_the_eigenvalues_dispersion_accounts_for_h2s_error(refinement: int) -> None:
    """
    T2: the error the oracle's dispersion alone predicts for H2's point source is
    within a factor of 2 of the error measured against the exact field, at 19 and 38
    points per wavelength, and the run is closer to that prediction than to the exact
    field: the dispersion, not a defect, is what that error is.
    """
    problem = convergence_level(refinement)
    exact = exact_pressure(problem)
    centre = np.array([problem.sources[0].depth, problem.sources[0].lateral], float)
    offsets = np.array(problem.receivers, dtype=np.float64) - centre
    records = np.arange(1, 181) * refinement - 1
    _, series = measured_pressure(problem)
    lattice_series = predicted_lattice_series(
        exact, offsets, problem.layers[0].tau, 2.0 * math.pi * problem.frequency
    )

    predicted = compare(lattice_series[records], exact[records]).rel_l2
    measured = compare(series[records], exact[records]).rel_l2
    unexplained = compare(series[records], lattice_series[records]).rel_l2

    assert measured == pytest.approx(H2_MEASURED[refinement], rel=0.2)
    assert 0.5 < predicted / measured < 2.0
    assert unexplained < UNEXPLAINED * measured


def test_the_lattice_wavenumber_is_the_eigenvalues_at_the_driving_frequency() -> None:
    """`wavenumber_at` inverts the eigenvalue: at the ``kappa`` it returns, the acoustic
    eigenvalue is ``exp(-i omega)``."""
    for omega in (0.05, 0.2, 0.5):
        kappa = wavenumber_at(omega, DIAGONAL, 0.8)

        assert acoustic_eigenvalue(kappa * DIAGONAL, 0.8) == pytest.approx(
            np.exp(-1j * omega), abs=1e-12
        )
