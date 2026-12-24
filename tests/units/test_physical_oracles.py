# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Absolute physical oracles: recorded SI output vs an independent solution.

Every relative test (SI vs lattice, CGS vs SI) compares two evaluations of
the SAME expression, so a self-consistent error passes them all — that is how
the hybrid time axis survived. An absolute oracle breaks the symmetry: it
predicts a number in SECONDS and METRES from an independent solution and
compares the recorded output against it.

The Taylor-Green test below does this for the athermal branch (the [@Taylor1923]
decaying-vortex solution). The other oracles cover the branches it cannot reach:

- **Compressible / Sod** vs the exact Euler Riemann solution — the only check
  that exercises the compressible temperature anchoring (C_T, ``R_lat = 1``,
  gas-constant resolution) against ground truth, since TGV is isothermal.
- **Acoustic** wavefront arrival at ``t = r/c0`` — one number, sensitive to any
  C_u / C_t slip on the acoustic path.
- **MHD resistive decay** measured in physical m^2/s — the SI counterpart of
  the lattice gate in ``tests/physics_schemes/mhd/test_mhd.py``, which
  additionally verifies C_nu (= C_x^2/C_t).

Method-of-exact-solution code verification [@Roache2002; @SalariKnupp2000], with
[@OberkampfTrucano2002] for the verification/validation vocabulary. The
Taylor-Green oracle this complements uses the 2D decaying-vortex solution of
[@Taylor1923]; the compressible oracle uses the exact Euler Riemann solution
[@Toro2009, Ch. 4] on the [@Sod1978] states.
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.config.components.riemann import RiemannIC
from neurde.config.physics.acoustic import AcousticParameters
from neurde.config.physics.compressible_fluids import CompressibleFluidsParameters
from neurde.config.physics.mhd import MhdParameters
from neurde.config.physics.weakly_compressible_isothermal_fluids import (
    WeaklyCompressibleParameters,
)
from neurde.initialization.context import InitializeContext
from neurde.reference.riemann.euler_1d import exact_riemann
from neurde.simulation.access import kinetic_solver_of
from neurde.simulation.rollout_results import forecast_on
from tests.support.assertions import present
from tests.support.cases import (
    CASE_ACOUSTIC_MONOPOLE,
    CASE_MHD_ORSZAG,
    CASE_SOD_SUBSONIC,
    CASE_TGV_RE50K,
    apply_unit_system,
    compose_case,
    load_case_initialize,
    parameters_of,
    riemann_in_units,
    set_multipole_sources,
    set_spatial_grid,
)
from tests.support.solvers import (
    build_solver,
    rollout_from_observables,
    solver_units,
)
from tests.support.unit_cases import close_form

pytestmark = pytest.mark.usefixtures("float64_default")


# --------------------------------------------------------------------------- #
#              MHD: resistivity measured in PHYSICAL units (m^2/s)             #
# --------------------------------------------------------------------------- #


def test_magnetic_decay_recovers_the_physical_resistivity() -> None:
    """
    A transverse magnetic mode decays as ``exp(-eta k^2 t)``.

    The lattice gate measures the LATTICE eta against the lattice
    wavenumber and step count. This SI version measures it in **m^2/s** against
    a wavenumber in **1/m** and a decay time in **seconds**, both derived from
    the physical discretization and the recorded time axis, and compares against
    ``eta_lattice * C_nu``. It therefore verifies the kinematic conversion
    factor C_nu = C_x^2/C_t and the physical clock together: the pre-fix hybrid
    time axis would have reported the decay over a wrong elapsed time and
    shifted the measured eta by ``N_ref``.

    Note on authoring: MHD's ``kinematic_viscosity`` and
    ``magnetic_resistivity`` are PHYSICAL config inputs (m^2/s under SI), each
    normalized by its own same-named scale factor — the same contract as
    shallow water's ``viscosity`` and compressible's ``dynamic_viscosity``.
    Every transport input in the repo now works this way (see the transport
    table in docs/units/index.qmd). So this test authors the PHYSICAL
    resistivity and asserts both
    that the physics reaches the right LATTICE value and that the measured decay
    recovers the authored physical eta against the physical clock.
    """
    n_x, n_y, n_steps = 32, 4, 90
    dx_p, dt_p = 2.0e-3, 5.0e-4  # m, s
    c_nu = dx_p**2 / dt_p  # m^2/s  (= C_x^2 / C_t)
    eta_lattice, nu_lattice = 0.1, 0.05
    # AUTHORED physically (m^2/s); the lattice values above are what the physics
    # must derive from them by dividing by C_nu = C_x^2/C_t.
    eta_physical = eta_lattice * c_nu
    nu_physical = nu_lattice * c_nu
    b0 = 1e-3
    k_lattice = 2.0 * math.pi / n_x
    k_physical = k_lattice / dx_p  # 1/m

    run_cfg = compose_case(CASE_MHD_ORSZAG)
    set_spatial_grid(run_cfg.simulation.discretization, [n_x, n_y])
    run_cfg.simulation.discretization.spatial.set_resolution(dx_p)
    run_cfg.simulation.discretization.temporal.set_steps(n_steps)
    run_cfg.simulation.discretization.temporal.set_resolution(dt_p)
    parameters = parameters_of(run_cfg, MhdParameters)
    parameters.reynolds = None
    parameters.prandtl_m = None
    # Authored in PHYSICAL units (m^2/s), like every other transport input.
    parameters.kinematic_viscosity = nu_physical
    parameters.magnetic_resistivity = eta_physical
    apply_unit_system(run_cfg, system="SI", density=1.0)
    solver, _ = build_solver(run_cfg)

    # Pin the PHYSICAL transport contract: the authored m^2/s value is divided
    # by its own scale factor C_nu = C_x^2/C_t to reach the lattice frame, so
    # the relaxation times see eta_l = eta_p / C_nu.
    with solver_units(solver):
        lattice = kinetic_solver_of(solver).physics.physics_parameters
    assert float(lattice.magnetic_resistivity) == pytest.approx(
        eta_physical / c_nu, rel=1e-12
    ), "MHD's magnetic_resistivity must normalize by its own L^2/t scale factor"
    assert float(lattice.kinematic_viscosity) == pytest.approx(
        nu_physical / c_nu, rel=1e-12
    ), "MHD's kinematic_viscosity must normalize by its own L^2/t scale factor"

    # Physical initial state: unit density (kg/m^3), fluid at rest, transverse
    # magnetic sine mode in the recorded magnetic-field units.
    b_scale = present(solver.context.units["magnetic_field"].factor)
    density = torch.ones(1, 1, n_x, n_y, dtype=torch.float64)
    velocity = torch.zeros(1, 2, n_x, n_y, dtype=torch.float64)
    magnetic = torch.zeros(1, 2, n_x, n_y, dtype=torch.float64)
    x_cells = torch.arange(n_x, dtype=torch.float64)
    magnetic[0, 1] = (
        (b0 * b_scale * torch.sin(k_lattice * x_cells)).unsqueeze(-1).expand(n_x, n_y)
    )
    observables = {
        "density": density,
        "velocity": velocity,
        "magnetic_field": magnetic,
    }
    results = rollout_from_observables(solver, observables, steps=n_steps)

    # Recorded output is PHYSICAL: B in its SI-ish units, time in seconds.
    b_y = results["magnetic_field"][0, 1]
    times = results["time"].flatten()
    sin_k = torch.sin(k_lattice * x_cells)

    def amplitude(step: int) -> float:
        return float(2.0 / n_x * torch.dot(b_y[step - 1].mean(dim=-1), sin_k))

    s1, s2 = 30, 90
    a1, a2 = amplitude(s1), amplitude(s2)
    assert a1 > 0.0 and a2 > 0.0, "magnetic mode lost sign — not pure decay"

    # Elapsed time in SECONDS, read from the recorded axis (not from the step
    # count) so a wrong clock shows up here.
    elapsed = float(times[s2 - 1] - times[s1 - 1])
    assert elapsed == pytest.approx((s2 - s1) * dt_p, rel=1e-12), (
        f"recorded elapsed time {elapsed} s != {(s2 - s1) * dt_p} s"
    )
    eta_measured = -math.log(a2 / a1) / (k_physical**2 * elapsed)
    assert eta_measured == pytest.approx(eta_physical, rel=0.02), (
        f"measured eta {eta_measured:.6g} m^2/s vs requested {eta_physical:.6g} "
        f"m^2/s (C_nu = {c_nu:.6g}); a wrong kinematic scale factor or clock "
        "moves this by that factor"
    )


# --------------------------------------------------------------------------- #
#            Acoustic: a wavefront must arrive at t = r / c0 seconds           #
# --------------------------------------------------------------------------- #


def test_acoustic_wavefront_arrives_at_r_over_c0_seconds() -> None:
    """
    A localized pressure pulse spreads at the ambient sound speed.

    The peak of the pulse passes a probe at radius ``r`` at ``t = r/c0`` —
    metres over m/s, read off the recorded time axis in seconds. A single-number
    oracle: the pre-fix hybrid clock would have reported this arrival ``N_ref``
    times too early.

    **The clock must satisfy the acoustic-Courant relation for c0 to be the
    physical propagation speed.** Populations stream one cell per step, so the
    lattice sound speed is ``sqrt(lat_ref_temperature)`` — a fixed property of the velocity
    set, not something the config chooses. The configured
    ``initial_conditions.fluid_sound_speed`` becomes the true physical speed only when

        dt_p = dx_p * sqrt(lat_ref_temperature) / c0        =>   c0^l = c0 * dt_p/dx_p = sqrt(lat_ref_temperature),

    which is exactly the anchoring the ``optimal`` discretization derives
    (``neurde/physics_schemes/acoustic.py``, ``acoustic_dt``). With an arbitrary
    ``given`` clock the pulse still travels at ``sqrt(lat_ref_temperature)`` cells/step and
    the configured c0 is then only the pressure-fluctuation coefficient — a
    subtlety documented in ``docs/kinetic-theory/acoustic.qmd``. This test
    therefore derives dt_p from c0 rather than picking one, so it also verifies
    that relation.
    """
    n = 96
    lat_ref_temperature = 1.0 / 3.0  # D2Q9 (asserted against the lattice below)
    c0_physical = 400.0  # m/s
    dx_p = 1.0e-2  # m
    dt_p = (
        dx_p * math.sqrt(lat_ref_temperature) / c0_physical
    )  # acoustic-Courant anchoring
    n_steps = 90

    run_cfg = compose_case(CASE_ACOUSTIC_MONOPOLE)
    set_spatial_grid(run_cfg.simulation.discretization, [n, n])
    run_cfg.simulation.discretization.spatial.set_resolution(dx_p)
    run_cfg.simulation.discretization.temporal.set_steps(n_steps)
    run_cfg.simulation.discretization.temporal.set_resolution(dt_p)
    parameters = parameters_of(run_cfg, AcousticParameters)
    parameters.reference = parameters.reference.model_copy(
        update={"density": 1.2, "fluid_sound_speed": c0_physical}
    )
    set_multipole_sources(run_cfg, None)  # a pure initial pulse, no driven source
    apply_unit_system(run_cfg, system="SI", density=1.2)
    solver, _ = build_solver(run_cfg)
    assert kinetic_solver_of(solver).lattice.reference_temperature == pytest.approx(
        lat_ref_temperature, rel=1e-15
    ), "this test's clock assumes the D2Q9 reference temperature"
    # With the anchored clock the configured c0 IS sqrt(lat_ref_temperature) in lattice units.
    c_u = dx_p / dt_p
    assert c0_physical / c_u == pytest.approx(math.sqrt(lat_ref_temperature), rel=1e-12)

    # A narrow Gaussian density bump at the centre (physical units).
    rho0 = 1.2
    amplitude = 1.0e-4 * rho0
    centre = n // 2
    yy, xx = torch.meshgrid(
        torch.arange(n, dtype=torch.float64),
        torch.arange(n, dtype=torch.float64),
        indexing="ij",
    )
    r2 = (xx - centre) ** 2 + (yy - centre) ** 2
    density = rho0 + amplitude * torch.exp(-r2 / (2.0 * 1.5**2))
    # The entropic equilibrium reads a temperature field. This physics is
    # isothermal at the lattice reference temperature, and the temperature gauge
    # is 1.0 here, so the physical and lattice values coincide.
    lat_ref_temperature = kinetic_solver_of(solver).lattice.reference_temperature
    observables = {
        "density": density.reshape(1, 1, n, n),
        "velocity": torch.zeros(1, 2, n, n, dtype=torch.float64),
        "temperature": torch.full(
            (1, 1, n, n), lat_ref_temperature, dtype=torch.float64
        ),
    }
    # Hand ``forward`` PHYSICAL observables and let it do the conversion and the
    # observable-only seeding, exactly as a real run does. Pre-normalizing and
    # pre-seeding here would hand it lattice-frame state, which its entry
    # conversion would then convert a second time -- harmless only while the
    # populations were unitless, and wrong by the density gauge now that they
    # carry the dimension of the moment they reconstruct.
    with torch.no_grad():
        fields = kinetic_solver_of(solver).make_fields(observables=observables)
        _, results = forecast_on(
            solver(
                fields, pred_length=n_steps, save_results=False, record_forecast=True
            )
        )

    times = results["time"].flatten()
    rho = results["density"][0, 0]  # (T, n, n), physical kg/m^3

    # Probe on the +x axis, far enough that the arrival is unambiguous but
    # inside the domain for the whole run. The PEAK crossing is used rather than
    # a threshold: a lattice front has a dispersive precursor that arrives ahead
    # of the pulse, so a small-threshold definition measures the precursor, not
    # the sound speed.
    probe_cells = 24
    radius_p = probe_cells * dx_p  # metres
    expected_arrival = radius_p / c0_physical  # seconds
    trace = (rho[:, centre + probe_cells, centre] - rho0).abs()
    assert float(trace.max()) > 0.0, "no signal reached the probe"
    arrival_time = float(times[int(torch.argmax(trace))])

    # Tolerance in CELLS of travel (the pulse has finite width), not a fixed
    # percentage.
    tolerance = 3.0 * dx_p / c0_physical
    assert abs(arrival_time - expected_arrival) < tolerance, (
        f"pulse peak passed the probe at {arrival_time:.6g} s, expected "
        f"{expected_arrival:.6g} s = r/c0 with r = {radius_p} m, "
        f"c0 = {c0_physical} m/s (tolerance {tolerance:.3g} s = 3 cells)"
    )
    # Restated as a speed in m/s, which is what a reader will check.
    measured_c0 = radius_p / arrival_time
    assert measured_c0 == pytest.approx(c0_physical, rel=0.15), (
        f"measured pulse speed {measured_c0:.6g} m/s vs c0 = {c0_physical} m/s"
    )


# --------------------------------------------------------------------------- #
#        Compressible: SI Sod vs the exact Euler Riemann solution              #
# --------------------------------------------------------------------------- #


def test_si_sod_shock_position_matches_the_exact_riemann_solution() -> None:
    """
    The compressible branch against ground truth, in metres and seconds.

    TGV cannot exercise the compressible path at all: it is isothermal, so the
    temperature anchoring (C_T = T_ref_p/lat_ref_temperature, ``R_lat = 1``, gas-constant
    resolution) never enters. Here the initial states are authored in SI, the
    exact Euler solution is evaluated from those same SI states at the recorded
    elapsed time, and the SHOCK POSITION is compared in metres.

    What makes this a genuine oracle rather than another self-consistent check:
    the test computes ``C_T = C_x^2/(R_p C_t^2)`` itself — a second
    implementation of the anchoring relation — and asserts the solver derived
    the same value. The authored physical states then feed BOTH the solver and
    the exact solution, so if the solver's lattice temperature were not
    ``lat_ref_temperature``, its sound speed (and hence the shock speed) would disagree with
    the exact solution's while the states stayed fixed.

    Metric: the position of the sharpest density gradient inside the central
    wave fan. Two reasons not to compare the whole profile: the case declares
    no boundary conditions, so streaming is periodic and the wrap-around
    interface launches a second wave system into the outer quarters (the
    profile-wide L1 is ~23% for that reason alone); and an LBM shock is smeared
    over several cells, so a pointwise norm measures resolution rather than wave
    speed. Position is set by the wave speed, i.e. by the clock and the
    conversion factors.

    Cost: ~25 s at 128 cells x 200 steps on CPU. Deliberately NOT marked
    ``slow`` — it is the only absolute oracle for the compressible branch, and a
    test skipped by default catches nothing.
    """
    n_x, n_y, n_steps = 128, 4, 200
    dx_p, dt_p = 1.0e-3, 1.0e-6  # m, s

    run_cfg = compose_case(CASE_SOD_SUBSONIC)
    set_spatial_grid(run_cfg.simulation.discretization, [n_x, n_y])
    run_cfg.simulation.discretization.spatial.set_resolution(dx_p)
    run_cfg.simulation.discretization.temporal.set_steps(n_steps)
    run_cfg.simulation.discretization.temporal.set_resolution(dt_p)

    # The physical equivalent of the case's lattice states: scale each IC by its
    # own factor so the LATTICE state is unchanged and the run is the same
    # physics, now carrying SI units (mirrors ``_convert_sod`` in
    # tests/normalization/test_unit_system_conversion.py).
    parameters = parameters_of(run_cfg, CompressibleFluidsParameters)
    ic = run_cfg.simulation.initial_conditions
    gamma = float(parameters.specific_heat_ratio)
    r_specific = 287.0  # J/(kg K), pinned so the anchor below is reproducible
    c_x, c_t = dx_p, dt_p
    # Second implementation of the anchoring relation (asserted against the
    # solver's own derivation below): C_T = C_x^2 / (R_p C_t^2) gives R_lat = 1.
    c_temperature = c_x**2 / (r_specific * c_t**2)
    c_density = 1.0
    lattice = RiemannIC.model_validate(present(ic).model_extra)
    run_cfg.simulation.initial_conditions = riemann_in_units(
        ic, {"density": c_density, "temperature": c_temperature}
    )
    # dynamic viscosity mu_p: m*L^(2-D)/t with m = C_rho*C_x^D, so the factor
    # is C_rho*C_x^2/C_t in every dimension.
    parameters.dynamic_viscosity = float(present(parameters.dynamic_viscosity)) * (
        c_density * c_x**2 / c_t
    )
    parameters.R_specific = r_specific
    apply_unit_system(run_cfg, system="SI", density=c_density)
    solver, discretization = build_solver(run_cfg)
    assert solver.context.units.conversion.characteristic_scales[
        "temperature"
    ] == pytest.approx(c_temperature, rel=1e-12), (
        "the EOS temperature anchoring did not produce the expected C_T"
    )

    initial = load_case_initialize(run_cfg)(
        kinetic_solver_of(solver), InitializeContext.from_run(run_cfg, discretization)
    )
    with torch.no_grad():
        _, results = forecast_on(
            solver(
                initial.fields,
                population_corrector=initial.population_corrector,
                pred_length=n_steps,
                save_results=False,
                record_forecast=True,
            )
        )

    times = results["time"].flatten()
    elapsed = float(times[-1])  # seconds
    assert elapsed == pytest.approx(n_steps * dt_p, rel=1e-12)

    density = results["density"][0, 0, -1].mean(dim=-1)  # (n_x,), kg/m^3
    x_centres = (torch.arange(n_x, dtype=torch.float64) + 0.5) * dx_p
    x0 = x_centres[n_x // 2].item()

    # Exact solution from the SAME physical states (p = rho R T).
    rho_l = present(lattice.left.density) * c_density
    rho_r = present(lattice.right.density) * c_density
    t_l = present(lattice.left.temperature) * c_temperature
    t_r = present(lattice.right.temperature) * c_temperature
    pressure_l = rho_l * r_specific * t_l
    pressure_r = rho_r * r_specific * t_r
    # Documentation-grade: the authored SI state is a physically sensible
    # Riemann problem (1 bar vs 0.45 bar at ~0.5 / 1.8 kg/m^3), not an artifact of
    # scaling a lattice number.
    assert pressure_l == pytest.approx(1.0e5, rel=1e-9)
    assert pressure_r == pytest.approx(0.45e5, rel=1e-9)

    exact = exact_riemann(
        rhoL=rho_l,
        uL=0.0,
        pL=pressure_l,
        rhoR=rho_r,
        uR=0.0,
        pR=pressure_r,
        gamma=gamma,
        x=x_centres,
        x0=x0,
        t=elapsed,
    )
    assert exact is not None

    # Central half only: the periodic wrap interface contaminates the outer
    # quarters (see the docstring).
    lo, hi = n_x // 4, 3 * n_x // 4

    def steepest_position(profile: torch.Tensor) -> float:
        """X (metres) of the largest |d rho / dx| inside the central window."""
        gradient = (profile[1:] - profile[:-1]).abs()[lo:hi]
        index = lo + int(torch.argmax(gradient))
        return float(x_centres[index])

    measured = steepest_position(density)
    expected = steepest_position(exact["density"])
    # Tolerance in CELLS. Measured agreement is ~4 cells out of 256; a wrong
    # temperature anchoring (R_lat != 1) changes the sound speed by O(1) and
    # would move the front by tens of cells.
    tolerance = 8.0 * dx_p
    assert abs(measured - expected) < tolerance, (
        f"shock front at {measured:.6g} m vs exact {expected:.6g} m at "
        f"t = {elapsed:.6g} s (tolerance {tolerance:.3g} m = 8 cells)"
    )


# --------------------------------------------------------------------------- #
#        Athermal: SI Taylor-Green vs the exact Navier-Stokes solution         #
# --------------------------------------------------------------------------- #


def test_si_tgv_matches_analytic_decay() -> None:
    """
    The full physical-units pipeline against an exact analytic solution.

    A real SI-units Taylor-Green rollout is compared with the exact incompressible
    Navier-Stokes solution ``u(x, t) = U0 sin(kx) cos(ky) exp(-2 nu k^2 t)`` [@Taylor1923]
    using ONLY physical quantities: the config inputs (Re, U0_p, dx_p, dt_p, rho0_p) and
    the recorded physical outputs. Every conversion factor is in the loop: a wrong C_u
    corrupts the recorded amplitude, a wrong C_nu or clock the measured decay rate, a wrong
    density gauge the lattice state the solver runs on. The tolerance covers the
    O(Ma^2) =
    1% compressibility error of the weakly-compressible approximation plus lattice effects.

    SI setup: water-like density, mm cells, and a clock chosen so the config's physical
    velocity amplitude is consistent with the physics' lattice-native
    ``velocity_init = mach * cs`` (the runtime Mach matching).
    """
    rho0_p, dx_p, dt_p = 997.0, 1.0e-3, 2.0e-2  # kg/m^3, m, s
    n, n_steps, reynolds, k_mode = 32, 220, 100.0, 1

    run_cfg = compose_case(CASE_TGV_RE50K)
    set_spatial_grid(run_cfg.simulation.discretization, [n, n])
    run_cfg.simulation.discretization.spatial.set_resolution(dx_p)
    run_cfg.simulation.discretization.temporal.set_steps(n_steps)
    run_cfg.simulation.discretization.temporal.set_resolution(dt_p)
    parameters = parameters_of(run_cfg, WeaklyCompressibleParameters)
    parameters.reynolds = reynolds
    # Closed-form equilibrium + BGK: no iterative-solver tolerance floor in the analytic
    # comparison (the same swap as the unit-system conversion tests).
    close_form(run_cfg)
    # Physical amplitude consistent with the runtime Mach matching:
    # u_l = mach * cs (gamma = R = 1, theta = 1/3), U0_p = u_l * C_u.
    u_l = float(parameters.mach) * math.sqrt(1.0 / 3.0)
    u0_p = u_l * (dx_p / dt_p)
    run_cfg.simulation.initial_conditions = present(
        run_cfg.simulation.initial_conditions
    ).model_copy(update={"velocity": u0_p, "density": rho0_p})
    apply_unit_system(run_cfg, system="SI", density=rho0_p)
    solver, discretization = build_solver(run_cfg)

    initial = load_case_initialize(run_cfg)(
        kinetic_solver_of(solver), InitializeContext.from_run(run_cfg, discretization)
    )
    with torch.no_grad():
        _, results = forecast_on(
            solver(
                initial.fields,
                population_corrector=initial.population_corrector,
                pred_length=n_steps,
                save_results=False,
                record_forecast=True,
            )
        )

    u_x = results["velocity"][0, 0]  # physical (denormalized at recording); (T, X, Y)

    def amplitude(step: int) -> float:
        return float(u_x[step - 1].abs().max())

    # Physical-only predictions from the CONFIG (no lattice quantities):
    # nu_p = U0_p L_p / Re with L_p the domain length; k_p = 2 pi k / L_p.
    length_p = n * dx_p
    nu_p = u0_p * length_p / reynolds
    k_p = 2.0 * math.pi * k_mode / length_p
    rate_p = 2.0 * nu_p * k_p**2  # analytic decay rate, 1/s
    t1, t2 = 20, 220
    a1, a2 = amplitude(t1), amplitude(t2)
    expected_ratio = math.exp(-rate_p * (t2 - t1) * dt_p)
    assert a2 / a1 == pytest.approx(expected_ratio, rel=0.02), (
        f"decay ratio {a2 / a1:.5f} vs analytic {expected_ratio:.5f} "
        f"(nu_p = {nu_p:.4g} m^2/s, k_p = {k_p:.4g} 1/m)"
    )
    # The recorded max |u_x| at t1 is the analytic U0_p exp(-rate t1) in m/s: the direct
    # C_u check.
    expected_a1 = u0_p * math.exp(-rate_p * t1 * dt_p)
    assert a1 == pytest.approx(expected_a1, rel=0.02), (
        f"amplitude {a1:.6g} m/s vs analytic {expected_a1:.6g} m/s (U0_p = {u0_p:.6g} m/s)"
    )

    # The time axis is the absolute oracle for the dual time channels (the check that
    # originally exposed the hybrid-units bug, docs/units/time-channels.qmd "Time channels"):
    # ``time`` is PHYSICAL seconds, so a step advances it by dt_p; ``time_convection`` is
    # DIMENSIONLESS domain crossings, a step advancing it by 1/convection_time_ref.
    time = results["time"].flatten()
    assert float(time[1] - time[0]) == pytest.approx(dt_p, rel=1e-10)
    assert float(time[0]) == pytest.approx(dt_p, rel=1e-10)
    # convection_time_ref = max(grid) / velocity_init (the resolver's velocity_init
    # priority), read while the physics sits in the lattice frame during forward().
    convection_time_ref = float(n / u_l)
    time_convection = results["time_convection"].flatten()
    assert float(time_convection[1] - time_convection[0]) == pytest.approx(
        1.0 / convection_time_ref, rel=1e-10
    )
    assert float(time_convection[-1]) == pytest.approx(
        float(time[-1]) / (convection_time_ref * dt_p), rel=1e-10
    )
