# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The cases a unit-system sweep runs: one physical problem written in lattice, SI and CGS
units, or under another density gauge or resolution, and the rollouts to compare.

Every case config ships in lattice units: resolution = 1, dt = 1, density gauge 1,
every characteristic scale exactly 1, and normalization the identity. The same problem
can be written in SI or CGS by choosing an anchor (how many metres / seconds / kilograms
one lattice unit stands for) and converting the config's dimensional values; the
solver must normalize back to the *same* lattice state and denormalize outputs by
constant per-variable factors.

The anchor is a power of two, so SI normalization is IEEE-754 exact:

    1 lattice length = 2 m = 200 cm
    1 lattice step   = 0.5 s
    density gauge    = 4 kg/m^dim (SI); the CGS gauge is the same physical density in
                       g/cm^dim, so it depends on the dimension (0.4 at dim 2)

Temperature is not part of the anchor: it is not a free gauge. The compressible physics
derives ``T_scale = L^2 / (R_phys t^2)`` from its equation of state (16 K per lattice
unit here, in SI and CGS alike, since kelvin is shared); the physics whose temperature
is the lattice variance have ``C_u^2``.

What the converters rewrite is read from the case's own config; what they cannot read
(the freestream speed has no config value, it is Mach times the sound speed) comes from
the lattice solver and is handed in as ``reference_velocity``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import torch
from neurde.config.collisions.bgk.bgk import BGKCollision
from neurde.config.components.closure import PolynomialClosure
from neurde.config.components.initial_conditions import CaseInitialConditions
from neurde.config.physics.acoustic import (
    AcousticLayer,
    AcousticMedium,
    AcousticParameters,
)
from neurde.config.physics.compressible_fluids import CompressibleFluidsParameters
from neurde.config.physics.mhd import MhdParameters
from neurde.config.physics.shallow_water import ShallowWaterParameters
from neurde.config.physics.weakly_compressible_isothermal_fluids import (
    WeaklyCompressibleParameters,
)
from neurde.config.run_models import NeurdeRunConfig
from neurde.lattice import velocity_set
from neurde.physics_schemes.base.freestream import freestream_speed
from neurde.physics_schemes.registry import get_physics_class
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base import BaseSolver
from tests.support.assertions import extra, narrow, present
from tests.support.cases import (
    CASE_ACOUSTIC_DIPOLE,
    CASE_ACOUSTIC_MONOPOLE,
    CASE_DOUBLY_PERIODIC_RE50K,
    CASE_HIT_RE50K,
    CASE_KOLMOGOROV_RE50K,
    CASE_MHD_COALESCENCE,
    CASE_MHD_ORSZAG,
    CASE_SOD_SUBSONIC,
    CASE_SOD_TRANSONIC,
    CASE_SWE_TEST_RUN,
    CASE_TGV_RE50K,
    SI_DENSITY,
    SI_LENGTH,
    SI_TIME,
    SOD_EOS_TEMPERATURE_SCALE,
    apply_lattice_gauge,
    apply_si_gauge,
    apply_si_sod_gauge,
    apply_unit_system,
    compose_case,
    multipole_sources,
    parameters_of,
    periodic_everywhere,
    riemann_in_units,
    set_spatial_grid,
)
from tests.support.solvers import build_solver, rollout_from_case_initialize
from tests.support.units import (
    all_scale_factors,
    driven_factors,
    factors_of,
    population_factors,
)

CGS_LENGTH = 200.0
CGS_TIME = 0.5
SYSTEMS = ("lattice", "SI", "CGS")

SI_TO_CGS_FUNDAMENTALS = {
    "mass": 1.0e3,
    "length": 1.0e2,
    "time": 1.0,
    "temperature": 1.0,
}
"""1 kg = 1e3 g and 1 m = 1e2 cm; seconds and kelvin are shared."""

SI_AIR_R_SPECIFIC = 287.05502277438535
"""R_universal / M_air in J / (kg K)."""


def reference_temperature_of(
    lattice_temperature: float, *, length: float, time: float
) -> str:
    """
    The override that states a lattice reference temperature in an SI case.

    The compressible physics' temperature gauge is ``length**2 / (R time**2)`` kelvin per
    lattice unit, so the lattice-unit ``reference.temperature`` of a shipped case is that
    much of it. Left as ``0.2`` in an SI case it is 0.2 K: a lattice temperature far above
    the lattice's range, whose equilibrium is negative everywhere and whose run goes
    non-finite.
    """
    kelvin = lattice_temperature * length**2 / (SI_AIR_R_SPECIFIC * time**2)
    return f"++physics.parameters.reference.temperature={kelvin!r}"


def cgs_density(dim: int) -> float:
    """
    The CGS density gauge naming the SAME physical density as the SI gauge.

    ``SI_DENSITY`` kg/m^dim is ``SI_DENSITY * 1e3 g / (1e2 cm)^dim`` g/cm^dim: 0.4 at
    dim 2, 0.004 at dim 3, 40 at dim 1.
    """
    return SI_DENSITY * 1.0e3 / (1.0e2**dim)


def si_to_cgs_conversion(
    dim: int, *, lattice_variance: bool = False
) -> dict[str, float]:
    """
    Per-variable SI -> CGS output conversion factors at spatial dimension *dim*.

    The temperature of a physics whose temperature is the lattice variance is a velocity
    squared, so its unit is not shared between the systems: ``(1e2)^2`` cm^2/s^2 per
    m^2/s^2.
    """
    fundamentals = {
        **SI_TO_CGS_FUNDAMENTALS,
        "temperature": SI_TO_CGS_FUNDAMENTALS["length"] ** 2
        if lattice_variance
        else 1.0,
    }
    return all_scale_factors(fundamentals, dim)


def anchor_factors(
    system: str, dim: int, *, temperature_scale: float | None = None
) -> dict[str, float]:
    """
    Lattice -> *system* per-variable scale factors at the anchor.

    A physical config value that must normalize back to a given lattice value is
    ``lattice_value * anchor_factors(system, dim)[name]``. The temperature scale is the
    equation of state's where the physics has one; without it, it is ``C_u^2``, the
    scale of the lattice variance.
    """
    length, time, density = {
        "SI": (SI_LENGTH, SI_TIME, SI_DENSITY),
        "CGS": (CGS_LENGTH, CGS_TIME, cgs_density(dim)),
    }[system]
    return all_scale_factors(
        {
            "mass": density * length**dim,
            "length": length,
            "time": time,
            "temperature": (length / time) ** 2
            if temperature_scale is None
            else temperature_scale,
        },
        dim,
    )


# --------------------------- rewriting a case into physical units --------------------------- #


def _with_initial_conditions(run_cfg: NeurdeRunConfig, **values: float) -> None:
    """Add *values* to the case's initial-conditions block."""
    stated = run_cfg.simulation.initial_conditions
    if stated is None:
        run_cfg.simulation.initial_conditions = CaseInitialConditions.model_validate(
            values
        )
    elif isinstance(stated, dict):
        run_cfg.simulation.initial_conditions = CaseInitialConditions.model_validate(
            {**stated, **values}
        )
    else:
        run_cfg.simulation.initial_conditions = stated.model_copy(update=values)


def convert_sod(
    run_cfg: NeurdeRunConfig, system: str, reference_velocity: float | None, *, dim: int
) -> None:
    """
    Sod Riemann states, dynamic viscosity and an explicit gas constant, in *system*.

    ``dynamic_viscosity`` is a TRUE dynamic viscosity (``m L^(2-D) / t``) and converts
    with its OWN factor. ``R_specific`` is pinned explicitly: default-fluid resolution
    would give R_universal / M_air, but the anchor needs R_lat = 1.
    """
    del reference_velocity
    if system == "lattice":
        return
    factors = anchor_factors(system, dim, temperature_scale=SOD_EOS_TEMPERATURE_SCALE)
    parameters = parameters_of(run_cfg, CompressibleFluidsParameters)
    run_cfg.simulation.initial_conditions = riemann_in_units(
        run_cfg.simulation.initial_conditions, factors
    )
    parameters.dynamic_viscosity = (
        present(parameters.dynamic_viscosity) * factors["dynamic_viscosity"]
    )
    parameters.R_specific = 1.0 * factors["R_specific"]


def convert_weakly(
    run_cfg: NeurdeRunConfig, system: str, reference_velocity: float | None, *, dim: int
) -> None:
    """TGV / HIT: the reference density and the explicit physical velocity amplitude."""
    if system == "lattice":
        return
    factors = anchor_factors(system, dim)
    reference = parameters_of(run_cfg, WeaklyCompressibleParameters).reference
    reference.density = present(reference.density) * factors["density"]
    if reference_velocity is not None:
        _with_initial_conditions(
            run_cfg, velocity=reference_velocity * factors["velocity"]
        )


def convert_mhd(
    run_cfg: NeurdeRunConfig, system: str, reference_velocity: float | None, *, dim: int
) -> None:
    """
    MHD: density, physical velocity and physical magnetic field (B0 = V0 convention).

    ``R_specific`` is NOT scaled: it is a lattice-pinned ``cs^2`` constant (= 1), enforced
    by the isothermal constraint ``temperature R gamma == reference_temperature``.
    """
    if system == "lattice":
        return
    factors = anchor_factors(system, dim)
    reference = parameters_of(run_cfg, MhdParameters).reference
    reference.density = present(reference.density) * factors["density"]
    if reference_velocity is not None:
        _with_initial_conditions(
            run_cfg,
            velocity=reference_velocity * factors["velocity"],
            magnetic_field=reference_velocity * factors["magnetic_field"],
        )


def convert_swe(
    run_cfg: NeurdeRunConfig, system: str, reference_velocity: float | None, *, dim: int
) -> None:
    """Shallow water: height and dam-break amplitude, gravity, kinematic viscosity (when authored; the case sets a Reynolds number)."""
    del reference_velocity
    if system == "lattice":
        return
    factors = anchor_factors(system, dim)
    parameters = parameters_of(run_cfg, ShallowWaterParameters)
    parameters.reference.height = parameters.reference.height * factors["height"]
    initial = present(run_cfg.simulation.initial_conditions)
    setattr(
        initial,
        "perturbation_amplitude",
        extra(initial, "perturbation_amplitude") * factors["height"],
    )
    parameters.gravity = parameters.gravity * factors["gravity"]
    if parameters.kinematic_viscosity is not None:
        parameters.kinematic_viscosity = (
            parameters.kinematic_viscosity * factors["kinematic_viscosity"]
        )


def _convert_acoustic_reference(
    run_cfg: NeurdeRunConfig, factors: dict[str, float], source_factor: float
) -> None:
    parameters = parameters_of(run_cfg, AcousticParameters)
    reference = parameters.reference
    reference.density = present(reference.density) * factors["density"]
    if parameters.kinematic_viscosity is not None:
        parameters.kinematic_viscosity = (
            parameters.kinematic_viscosity * factors["kinematic_viscosity"]
        )
    medium = narrow(parameters.medium, AcousticMedium) if parameters.medium else None
    if medium is not None:
        medium.interfaces = [
            x * factors["interface_position"] for x in medium.interfaces
        ]
        for layer in medium.layers:
            layer.fluid_sound_speed = (
                layer.fluid_sound_speed * factors["fluid_sound_speed"]
            )
            layer.density = present(layer.density) * factors["density"]
            layer.kinematic_viscosity = (
                present(layer.kinematic_viscosity) * factors["kinematic_viscosity"]
            )
    source = multipole_sources(run_cfg)[0]
    source.amplitude = source.amplitude * source_factor
    source.position = [x * factors["source_position"] for x in source.position]
    source.width = source.width * factors["source_width"]
    control = run_cfg.runtime_control
    assert control is not None
    for track in control.tracks.values():
        # The source's gain is a sinusoid of the case's clock: its angular frequency is
        # a rate of the case's own time.
        parameters = track.model_extra
        assert parameters is not None
        parameters["omega"] = parameters["omega"] / factors["time"]


def convert_acoustic(
    run_cfg: NeurdeRunConfig, system: str, reference_velocity: float | None, *, dim: int
) -> None:
    """
    Acoustic monopole: reference density and sound speed, kinematic viscosity, and the
    source: its amplitude, a mass-density rate (``q``), its place and width, and the
    angular frequency of its waveform.
    """
    del reference_velocity
    if system == "lattice":
        return
    factors = anchor_factors(system, dim)
    _convert_acoustic_reference(run_cfg, factors, factors["q"])


def convert_acoustic_dipole(
    run_cfg: NeurdeRunConfig, system: str, reference_velocity: float | None, *, dim: int
) -> None:
    """
    Acoustic dipole: as the monopole, but the source feeds the MOMENTUM (``F_src``), so
    its amplitude scales by the force-density factor ``m L^(1-dim) / t^2``, not the
    mass-rate one. The two coincide only under a pure density gauge with unit time, which
    is why the gauge sweeps never caught the difference.
    """
    del reference_velocity
    if system == "lattice":
        return
    factors = anchor_factors(system, dim)
    _convert_acoustic_reference(run_cfg, factors, factors["F_src"])


def tweak_acoustic(run_cfg: NeurdeRunConfig, grid: tuple[int, ...]) -> None:
    """Put the otherwise off-grid source at the centre and close the box
    periodically."""
    multipole_sources(run_cfg)[0].position = [grid[0] // 2, grid[1] // 2]
    run_cfg.simulation.boundary_conditions = periodic_everywhere(2)


def tweak_acoustic_medium(run_cfg: NeurdeRunConfig, grid: tuple[int, ...]) -> None:
    """
    The monopole over a layered medium: the lattice's own sound speed over twice it, the
    denser lower layer relaxing at a different time, the interface just below the source
    (every value stated in lattice units, which the converter rewrites).
    """
    tweak_acoustic(run_cfg, grid)
    sound_speed = velocity_set("D2Q9").reference_temperature ** 0.5
    parameters_of(run_cfg, AcousticParameters).medium = AcousticMedium(
        axis=0,
        interfaces=[grid[0] // 2 + 1],
        layers=[
            AcousticLayer(
                fluid_sound_speed=sound_speed, density=1.0, kinematic_viscosity=0.1
            ),
            AcousticLayer(
                fluid_sound_speed=2.0 * sound_speed,
                density=1.5,
                kinematic_viscosity=0.4,
            ),
        ],
    )


def tweak_tgv3d(run_cfg: NeurdeRunConfig, grid: tuple[int, ...]) -> None:
    """Swap the D2Q9 lattice for D3Q27 and reset its shifts and periodic axes."""
    run_cfg.simulation.lattice.type = "D3Q27"
    run_cfg.simulation.lattice.shifts = [0.0] * len(grid)
    run_cfg.simulation.boundary_conditions = periodic_everywhere(len(grid))


Convert = Callable[[NeurdeRunConfig, str, float | None], None]


@dataclass(frozen=True)
class UnitCase:
    """One case a unit sweep runs, with what it takes to write it in another system."""

    id: str
    case: str
    grid: tuple[int, ...]
    dim: int = 2
    """The dimension the units are built for: the physics dimension, which the sod
    strips author as 1 on their 2-D grid."""
    convert: Callable[..., None] | None = None
    """Rewrites the dimensional config values into the target system's units."""
    tweak: Callable[[NeurdeRunConfig, tuple[int, ...]], None] | None = None
    """Config edits applied to every variant (grid shrink helpers)."""
    eos_temperature_scale: float | None = None
    """The equation-of-state temperature scale at the anchor; None for a physics whose
    temperature is the lattice variance (scale ``C_u^2``)."""
    cgs_rtol: float = 1e-12
    cgs_atol: float = 1e-13
    """CGS-vs-SI tolerance; the iterative entropic and Levermore solvers need
    headroom."""
    closed_form: bool = False
    """Swap the iterative entropic equilibrium and collision for the closed-form
    polynomial equilibrium and plain BGK, so a comparison is not floored by the solver's
    iteration tolerance."""
    equilibrium_start: bool = False
    """
    Start a gauge rollout on the equilibrium of the observables.

    The consistent start stops at a tolerance, and the two gauges of a nonlinear source
    (the Powell source of the MHD) can stop it one step apart (18 and 17 steps), so that
    they agree to 1e-6 and not to the bit.
    """
    steps: int = 3
    """Steps of a gauge or resolution rollout."""
    gauge: float | None = None
    """The rescaled density gauge a gauge sweep compares against ``gauge_base``."""
    gauge_base: float = 1.0
    gauge_keys: tuple[str, ...] = ("density", "velocity")

    @property
    def lattice_variance(self) -> bool:
        """Whether the case's physics states its temperature as the lattice variance."""
        physics_type = compose_case(self.case).simulation.physics.type
        return get_physics_class(physics_type).PhysicsParameters.lattice_variance

    def temperature_scale(self, length: float, time: float) -> float:
        """
        The temperature scale of the case in a system of this *length* and *time*:

        the equation of state's, or ``C_u^2``.
        """
        if self.eos_temperature_scale is not None:
            return self.eos_temperature_scale
        return (length / time) ** 2 if self.lattice_variance else 1.0


UNIT_CASES: dict[str, UnitCase] = {
    case.id: case
    for case in (
        UnitCase(
            "sod",
            CASE_SOD_SUBSONIC,
            (48, 5),
            dim=1,
            convert=convert_sod,
            eos_temperature_scale=SOD_EOS_TEMPERATURE_SCALE,
            cgs_rtol=1e-9,
            cgs_atol=1e-12,
            steps=4,
            gauge=SI_DENSITY * 2.0,
            gauge_base=SI_DENSITY,
            gauge_keys=("density", "velocity", "temperature"),
        ),
        UnitCase(
            "sod_transonic",
            CASE_SOD_TRANSONIC,
            (48, 5),
            dim=1,
            convert=convert_sod,
            eos_temperature_scale=SOD_EOS_TEMPERATURE_SCALE,
            cgs_rtol=1e-9,
            cgs_atol=1e-12,
        ),
        UnitCase(
            "tgv",
            CASE_TGV_RE50K,
            (16, 16),
            convert=convert_weakly,
            closed_form=True,
            gauge=2.0,
        ),
        UnitCase(
            "hit",
            CASE_HIT_RE50K,
            (16, 16),
            convert=convert_weakly,
            closed_form=True,
            gauge=2.0,
        ),
        UnitCase(
            "acoustic",
            CASE_ACOUSTIC_MONOPOLE,
            (32, 32),
            convert=convert_acoustic,
            tweak=tweak_acoustic,
            steps=5,
            gauge=2.0,
        ),
        UnitCase(
            "acoustic_medium",
            CASE_ACOUSTIC_MONOPOLE,
            (32, 32),
            convert=convert_acoustic,
            tweak=tweak_acoustic_medium,
            steps=5,
            gauge=2.0,
        ),
        UnitCase(
            "acoustic_dipole",
            CASE_ACOUSTIC_DIPOLE,
            (32, 32),
            convert=convert_acoustic_dipole,
            tweak=tweak_acoustic,
        ),
        UnitCase(
            "mhd",
            CASE_MHD_ORSZAG,
            (16, 16),
            convert=convert_mhd,
            cgs_rtol=1e-9,
            gauge=4.0,
            gauge_keys=("density", "velocity", "magnetic_field"),
            equilibrium_start=True,
        ),
        UnitCase(
            "mhd_coalescence",
            CASE_MHD_COALESCENCE,
            (16, 16),
            convert=convert_mhd,
            cgs_rtol=1e-9,
        ),
        UnitCase("swe", CASE_SWE_TEST_RUN, (16, 16), convert=convert_swe),
        UnitCase(
            "tgv3d",
            CASE_TGV_RE50K,
            (8, 8, 8),
            dim=3,
            convert=convert_weakly,
            tweak=tweak_tgv3d,
            closed_form=True,
            steps=2,
            gauge=2.0,
        ),
        UnitCase(
            "doubly_periodic",
            CASE_DOUBLY_PERIODIC_RE50K,
            (16, 16),
            closed_form=True,
            gauge=2.0,
        ),
        UnitCase(
            "kolmogorov",
            CASE_KOLMOGOROV_RE50K,
            (16, 16),
            closed_form=True,
            gauge=2.0,
        ),
    )
}

WIRING_CASES = (
    "sod",
    "sod_transonic",
    "tgv",
    "hit",
    "acoustic",
    "acoustic_dipole",
    "mhd",
    "mhd_coalescence",
    "swe",
)
"""The cases whose scale-factor wiring is pinned (its 2-D spot values do not generalize
to the 3-D strip)."""

THREE_WAY_CASES = (
    *WIRING_CASES[:2],
    "tgv",
    "hit",
    "tgv3d",
    *WIRING_CASES[4:],
    "acoustic_medium",
)
"""The cases that run end to end in lattice, SI and CGS."""

GAUGE_CASES = tuple(case.id for case in UNIT_CASES.values() if case.gauge is not None)
"""The cases with a free density gauge to sweep."""


def _base_run(spec: UnitCase, steps: int) -> NeurdeRunConfig:
    """*spec*'s case on its shrunk grid, with its tweak and closed-form swap applied."""
    run_cfg = compose_case(spec.case)
    set_spatial_grid(run_cfg.simulation.discretization, spec.grid)
    run_cfg.simulation.discretization.temporal.set_steps(steps)
    if spec.tweak is not None:
        spec.tweak(run_cfg, spec.grid)
    return run_cfg


def close_form(run_cfg: NeurdeRunConfig) -> None:
    present(run_cfg.simulation.equilibrium_closure)["F"] = PolynomialClosure(
        type="polynomial"
    )
    run_cfg.simulation.collision = BGKCollision()


def unit_case_run(
    spec: UnitCase,
    system: str,
    *,
    steps: int = 4,
    reference_velocity: float | None = None,
) -> NeurdeRunConfig:
    """*spec* written in *system* (lattice, SI or CGS) at the anchor, for *steps*
    steps."""
    run_cfg = _base_run(spec, steps)
    if spec.convert is not None:
        spec.convert(run_cfg, system, reference_velocity, dim=spec.dim)
    if spec.closed_form:
        close_form(run_cfg)
    if system == "lattice":
        apply_lattice_gauge(run_cfg, density=1.0)
    else:
        length, time, density = {
            "SI": (SI_LENGTH, SI_TIME, SI_DENSITY),
            "CGS": (CGS_LENGTH, CGS_TIME, cgs_density(spec.dim)),
        }[system]
        run_cfg.simulation.discretization.spatial.set_resolution(length)
        run_cfg.simulation.discretization.temporal.set_resolution(time)
        apply_unit_system(run_cfg, system=system, density=density)
    return run_cfg


@cache
def unit_case_solver(spec: UnitCase, system: str) -> BaseSolver:
    """
    A built solver for *spec* in *system*, shared by every caller.

    Read from it; do not step or mutate it.
    """
    return build_solver(unit_case_run(spec, system))[0]


# ----------------------------------- the three-way rollout ----------------------------------- #


@dataclass
class ThreeWay:
    """One case run in lattice, SI and CGS units, with the recordings to compare."""

    spec: UnitCase
    solvers: dict[str, BaseSolver]
    recordings: dict[str, dict[str, torch.Tensor]]
    """Every recorded tensor (populations and observables), by system then name."""
    driven: dict[str, float]
    """The factor of each value runtime control drove, which no physics' table has."""

    def lattice_recording_in(self, system: str, name: str) -> torch.Tensor:
        """
        The lattice run's recording of *name*, as a run in *system* records it.

        Through the same host bracket as rollout I/O (solver units, then the target case
        system), not a post-hoc ``recording * factor`` that can disagree by a few ULP
        after the step loop. A dimensionless name is the recording itself.
        """
        recorded = self.recordings["lattice"][name]
        target = self.solvers[system]
        if name not in factors_of(target.context.units):
            return recorded
        in_solver_units = self.solvers["lattice"].to_solver_units({name: recorded})
        return target.to_case_units(in_solver_units)[name]

    def cgs_in_si_frame(self, name: str) -> tuple[torch.Tensor, torch.Tensor, float]:
        """
        The CGS recording of *name* mapped back to SI, the SI recording, and the factor.

        Compared in the **SI frame** (``cgs / factor`` against ``si``), not ``cgs``
        against ``si * factor``: an absolute tolerance is then independent of how large
        the CGS scale is. A Levermore residual of ~1e-14 in lattice velocity is ~4e-14 in
        SI (scale 4) but ~4e-12 in CGS (scale 400). Populations convert by the factor of
        the quantity their moment reconstructs; a dimensionless name has factor 1.
        """
        si, cgs = self.recordings["SI"][name], self.recordings["CGS"][name]
        if name not in factors_of(self.solvers["SI"].context.units):
            return cgs, si, 1.0
        oracle = si_to_cgs_conversion(
            self.spec.dim, lattice_variance=self.spec.lattice_variance
        )
        physics_cls = type(self.solvers["SI"].physics)
        factor = {
            **oracle,
            **population_factors(physics_cls, oracle, self.spec.dim),
            **self.driven,
        }[name]
        return cgs / factor, si, factor


def three_way_rollouts(spec: UnitCase, *, steps: int = 4) -> ThreeWay:
    """
    *spec* rolled out in lattice, SI and CGS from the same lattice state.

    The lattice solver is built first so the freestream velocity (no config value) can
    be read and handed to the SI and CGS runs as a physical velocity; every variant then
    starts from the same state.
    """
    lattice_run = unit_case_run(spec, "lattice", steps=steps)
    lattice_solver, lattice_grid = build_solver(lattice_run)
    try:
        reference_velocity: float | None = freestream_speed(
            kinetic_solver_of(lattice_solver).physics
        )
    except KeyError:
        reference_velocity = None

    runs = {"lattice": (lattice_run, lattice_solver, lattice_grid)}
    for system in ("SI", "CGS"):
        run_cfg = unit_case_run(
            spec, system, steps=steps, reference_velocity=reference_velocity
        )
        solver, grid = build_solver(run_cfg)
        runs[system] = (run_cfg, solver, grid)

    recordings: dict[str, dict[str, torch.Tensor]] = {}
    for system, (run_cfg, solver, grid) in runs.items():
        dists, variables = rollout_from_case_initialize(
            solver, run_cfg, grid, steps=steps
        )
        recordings[system] = {**dists, **variables}
    return ThreeWay(
        spec=spec,
        solvers={system: solver for system, (_, solver, _) in runs.items()},
        recordings=recordings,
        driven=driven_factors(lattice_run.runtime_control, spec.dim),
    )


# ------------------------------------- gauge and resolution ------------------------------------- #


def gauge_rollout(
    spec: UnitCase, density: float, *, equilibrium_start: bool | None = None
) -> dict[str, torch.Tensor]:
    """
    *spec*'s recorded observables under the free density gauge *density* (SI).

    The sod strip is rewritten into physical Riemann states at the SI anchor first; the
    other cases author their physical values as gauge-independent numbers. The rollout
    starts on the equilibrium when *equilibrium_start* is true, or by default when the case
    asks for it (``UnitCase.equilibrium_start``).
    """
    if equilibrium_start is None:
        equilibrium_start = spec.equilibrium_start
    run_cfg = _base_run(spec, spec.steps)
    if spec.closed_form:
        close_form(run_cfg)
    if spec.convert is convert_sod:
        apply_si_sod_gauge(run_cfg, density=density)
    else:
        apply_si_gauge(run_cfg, density=density)
    solver, discretization = build_solver(run_cfg)
    return rollout_from_case_initialize(
        solver,
        run_cfg,
        discretization,
        steps=spec.steps,
        equilibrium_start=equilibrium_start,
    )[1]


def resolution_run(
    spec: UnitCase, *, length: float, time: float, density: float = 1.0
) -> NeurdeRunConfig:
    """
    *spec* in SI with resolutions *length* and *time*, the same problem at another
    scale.

    The transport input is the one quantity whose rescale does not cancel: dynamic
    viscosity is ``m L^(2-D) / t = density L^2 / t``, so holding a fixed PHYSICAL value
    while refining changes the cell Reynolds number and the lattice relaxation time. The
    sod strip's authored viscosity is therefore scaled by its own factor to hold the
    LATTICE tau fixed, and its gas constant pinned to 1 (under SI it would resolve to
    air's 287 J/(kg K), a different lattice state and not the same problem at another
    gauge).
    """
    run_cfg = _base_run(spec, spec.steps)
    apply_si_gauge(run_cfg, density=density, length=length, time=time)
    if spec.convert is convert_sod:
        parameters = parameters_of(run_cfg, CompressibleFluidsParameters)
        parameters.R_specific = 1.0
        parameters.dynamic_viscosity = (
            present(parameters.dynamic_viscosity) * density * length**2 / time
        )
    return run_cfg


def resolution_rollout(
    spec: UnitCase, *, length: float, time: float
) -> dict[str, torch.Tensor]:
    """The recorded observables of *spec* at resolutions *length* and *time*."""
    run_cfg = resolution_run(spec, length=length, time=time)
    solver, discretization = build_solver(run_cfg)
    return rollout_from_case_initialize(
        solver, run_cfg, discretization, steps=spec.steps
    )[1]


# ------------------------------- the sod strip's gas constant ------------------------------- #


def sod_run_with_user_temperature_scale(temperature: float) -> NeurdeRunConfig:
    """
    Sod at the SI anchor with a user-supplied temperature characteristic scale.

    The compressible physics overrides it with the equation-of-state value, so it must not
    reach the result: temperature is not a free gauge.
    """
    spec = UNIT_CASES["sod"]
    run_cfg = _base_run(spec, spec.steps)
    apply_si_sod_gauge(run_cfg, density=1.0)
    apply_unit_system(run_cfg, system="SI", density=1.0, temperature=temperature)
    return run_cfg


def sod_run_with_gas_constant(
    system: str,
    *,
    molar_mass: float | None = None,
    R_specific: float | None = None,  # noqa: N803
    fluid: str | None = None,
    steps: int = 4,
) -> NeurdeRunConfig:
    """
    Sod at the anchor in *system* (lattice, SI or CGS), with its gas-constant inputs.

    No gas constant is injected: only the named inputs are set, so the fluid / molar-mass
    resolution runs for real. Under SI or CGS the anchor's resolutions and density gauge
    are applied; under lattice nothing is.
    """
    spec = UNIT_CASES["sod"]
    run_cfg = _base_run(spec, steps)
    parameters = parameters_of(run_cfg, CompressibleFluidsParameters)
    if molar_mass is not None:
        parameters.molar_mass = molar_mass
    if R_specific is not None:
        parameters.R_specific = R_specific
    if fluid is not None:
        parameters.fluid = fluid
    if system == "lattice":
        apply_lattice_gauge(run_cfg, density=1.0)
        return run_cfg
    length, time, density = {
        "SI": (SI_LENGTH, SI_TIME, SI_DENSITY),
        "CGS": (CGS_LENGTH, CGS_TIME, cgs_density(spec.dim)),
    }[system]
    run_cfg.simulation.discretization.spatial.set_resolution(length)
    run_cfg.simulation.discretization.temporal.set_resolution(time)
    apply_unit_system(run_cfg, system=system, density=density)
    return run_cfg
