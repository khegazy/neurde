# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
One acoustic problem stated once, in lattice units, and run in any unit system.

A problem (`AcousticProblem`) is a box, a medium of layers, sources and receivers, all in
cells, steps and lattice values. An anchor (`Anchor`) says what one cell, one step and one
unit of lattice density are in a unit system. `acoustic_run` writes the problem into the
case in that system; `measured_pressure` runs it and `exact_pressure` solves the exact
reference of `neurde.reference.acoustic` with the same physical inputs. A run in physical
units must reproduce its lattice twin (its pressure is ``C_p`` times the twin's), and both
must agree with the reference to the lattice's own error.

Every factor here is the plain arithmetic of the conversion table [@Krueger2017, Ch. 7]: ``C_u = C_x / C_t``, ``C_nu = C_x^2 / C_t``,
``C_p = C_rho C_u^2``, a mass-density rate ``C_rho / C_t`` and a force density
``C_rho C_x / C_t^2`` (a density is mass per D-volume, so per area in 2-D). Nothing is read
from ``neurde.units``: an oracle built from the solver's own factors would carry a unit defect
into the answer.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from neurde.config.common.boundary_conditions import BoundaryConditions
from neurde.config.common.sources import MultipoleSourceConfig
from neurde.config.common.units import UnitsConfig
from neurde.config.components.closure import PolynomialClosure
from neurde.config.physics.acoustic import (
    AcousticLayer,
    AcousticMedium,
    AcousticParameters,
)
from neurde.config.run_models import NeurdeRunConfig
from neurde.forcing.laws.multipole import MultipoleSourcesLaw
from neurde.physics_schemes.acoustic.parameters import AcousticPhysicsParameters
from neurde.physics_schemes.acoustic.physics import Acoustic
from neurde.reference.acoustic import (
    Emitter,
    Interface,
    Layer,
    LayeredHalfSpace,
    fdtd,
    solve,
)
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base import BaseSolver
from tests.support.acoustic_interface import Medium
from tests.support.acoustic_reference import gaussian_monopole, ricker, viscous_monopole
from tests.support.acoustic_standing_wave import SOUND_SPEED, THETA_0
from tests.support.assertions import narrow, present
from tests.support.cases import compose_case, parameters_of, set_multipole_sources
from tests.support.solvers import (
    build_solver,
    rollout_from_observables,
    solver_units,
)

BASE_CASE = "acoustic/dipole"
"""A periodic D2Q9 acoustic box under BGK; every number of it is overridden."""

SOURCE_REACH = 4.5
"""Widths out to which a Gaussian source is kept in the reference: its profile is
``2^(-4.5^2) = 8e-7`` there, below every tolerance a comparison uses."""

ONSET = 1.34
"""Periods before its peak at which a Ricker wavelet first reaches ``1e-6`` of its peak
(``(1 - 2a^2) e^(-a^2) = 1e-6`` at ``a = pi f t = 4.2``)."""

SPONGE = {"type": "neuman", "absorbing": {"width": 60, "sigma_max": 0.3}}
"""
The open face of the cases of [@Xia2022].

It is a Neumann face behind a 60-cell sponge that removes up to 30 % of the departure
from rest per step (cells and steps in every unit system).
"""


@dataclass(frozen=True, slots=True)
class Anchor:
    """
    What a cell, a step and a unit of lattice density are in a unit system.

    The lattice anchor is the identity. A physical one names its system, the length of a
    cell (``C_x``), the duration of a step (``C_t``), the density gauge (``C_rho``, mass
    per D-volume in the system's units), and may state
    the ambient pressure the recorded fluctuation is measured about. The temperature unit
    is ``C_T = C_u^2``: ``theta_0`` is a velocity squared.
    """

    system: Literal["lattice", "SI", "CGS"] = "lattice"
    dx: float = 1.0
    dt: float = 1.0
    density: float = 1.0
    p_ref: float | None = None

    @property
    def velocity(self) -> float:
        """``C_u = C_x / C_t``."""
        return self.dx / self.dt

    @property
    def temperature(self) -> float:
        """``C_T = C_u^2``."""
        return self.velocity**2

    @property
    def viscosity(self) -> float:
        """``C_nu = C_x^2 / C_t``."""
        return self.dx * self.dx / self.dt

    @property
    def pressure(self) -> float:
        """``C_p = C_rho C_u^2``."""
        return self.density * self.velocity**2

    def amplitude(self, kind: Literal["monopole", "dipole"]) -> float:
        """A source amplitude's factor: a mass-density rate, or a force density."""
        if kind == "monopole":
            return self.density / self.dt
        return self.density * self.dx / self.dt**2


LATTICE = Anchor()


def lattice_viscosity(layer: Medium) -> float:
    """
    The lattice viscosity of a layer of ``(n, tau)``, ``n^2 theta_0 (tau - 1/2)`` (REF
    Eq. 14), written out here rather than read from ``neurde.units.relaxation``, so that a
    defect there cannot cancel between the case written and the oracle.
    """
    return layer.n**2 * THETA_0 * (layer.tau - 0.5)


@dataclass(frozen=True, slots=True)
class Restatement:
    """
    A small problem's numbers written in a physical unit system (S8 and SL8 of the
    acoustic validation log):

    lengths and speeds in the system's units (centimetres in CGS), the rest density and
    its gauge in mass per area, and a step of ``dx / (sqrt(3) c)``, so that the lattice
    carries the medium's sound speed ``c`` (REF Eq. 18).
    """

    system: Literal["SI", "CGS"]
    dx: float
    sound_speed: float
    rest_density: float
    density_gauge: float
    tau: float = 0.505
    points_per_wavelength: float = 16.0
    p_ref: float | None = None

    @property
    def anchor(self) -> Anchor:
        """The anchor this restatement writes a lattice problem in."""
        return Anchor(
            self.system,
            dx=self.dx,
            dt=self.dx / (math.sqrt(3.0) * self.sound_speed),
            density=self.density_gauge,
            p_ref=self.p_ref,
        )

    @property
    def lattice_density(self) -> float:
        """The rest density in lattice units: the density over its gauge."""
        return self.rest_density / self.density_gauge


RESTATEMENTS = (
    Restatement("SI", 1.0e-3, 343.0, 1.204, 1.204, tau=0.505),
    Restatement(
        "SI",
        10.0,
        5000.0,
        3000.0,
        1.0,
        tau=0.8,
        points_per_wavelength=24.0,
        p_ref=1.0e5,
    ),
    Restatement("CGS", 37.0, 1.48e5, 0.1, 4.0, tau=0.6, points_per_wavelength=20.0),
    Restatement("SI", 1.2840254166877414, 50.0, 1.0, 1.0, tau=0.75),
    Restatement(
        "CGS",
        0.1,
        5.0e3,
        0.05,
        0.05,
        tau=0.505,
        points_per_wavelength=18.0,
        p_ref=1.0e5,
    ),
    Restatement("SI", 0.02, 1480.0, 1000.0, 1.0, tau=0.7, points_per_wavelength=22.0),
    Restatement("SI", 0.3, 50.0, 2.7, 4.0, tau=0.55),
    Restatement("CGS", 730.0, 3.43e4, 12.0, 1.0, tau=0.8, points_per_wavelength=24.0),
)
"""
Restatements over the ranges of S8 of the acoustic validation log: a cell from a millimetre to ten metres, a sound
speed from 50 to 5000 m/s, a rest density over five decades under a gauge of one, itself
or four, a temperature gauge of one or 300, tau from 0.505 to 0.8, 16 to 24 points per
wavelength, an ambient pressure or none.

The fourth is the example the Hypothesis sweep of the acoustic validation log shrank to when it found the
interface that moved a cell (F8 of the log); the sweep itself ran during the work, and
its draws are frozen here because a rollout is tested by example (tests/README.md rule
11).
"""


@dataclass(frozen=True, slots=True)
class Source:
    """A Gaussian multipole source, in cells and lattice units."""

    kind: Literal["monopole", "dipole"]
    depth: int
    lateral: int
    amplitude: float
    width: float
    direction: tuple[float, float] = (1.0, 0.0)


@dataclass(frozen=True, slots=True)
class AcousticProblem:
    """
    One problem in lattice units: a ``(depth, lateral)`` box at rest, a medium, sources
    driven by one Ricker wavelet, and the receivers it is read at.

    The medium is *layers* along the depth (axis 0), with *interfaces* the first cell of
    each layer after the first (the reference's ``Interface(x0 - 1/2)``). A single layer of
    ``n = 1`` is the uniform medium, which a case states without a ``medium`` block.
    """

    grid: tuple[int, int]
    steps: int
    frequency: float
    """The Ricker wavelet's peak frequency, cycles per step."""
    sources: tuple[Source, ...]
    receivers: tuple[tuple[int, int], ...]
    layers: tuple[Medium, ...] = (Medium(1.0),)
    interfaces: tuple[int, ...] = ()
    ramp: int = 0
    """Cells about the one interface over which two layers go linearly from one to the
    other, a third layer between them (`tests.support.acoustic_interface.layered`); none
    by default, a jump."""
    boundary: Literal["periodic", "sponge"] = "periodic"
    kernel: tuple[str, ...] = ()
    """Overrides of ``solver.interpolation``: required where a link scale is
    fractional."""
    lead: float = 2.5
    """Periods of the wavelet before its peak: 2.5 starts it below 1e-18, the Ricker
    track's own default of 1.5 from about -1e-8."""

    @property
    def delay(self) -> float:
        """The wavelet's peak, ``lead / f`` steps."""
        return self.lead / self.frequency

    @property
    def uniform(self) -> bool:
        """Whether the case states no medium: one layer at the lattice's sound speed."""
        return len(self.layers) == 1 and self.layers[0].n == 1.0

    def layer_of(self, depth: float) -> Medium:
        """The layer that holds a node at *depth*: one on an interface is below it."""
        return self.layers[sum(depth >= x0 for x0 in self.interfaces)]

    def time_scales(self) -> list[float]:
        """
        The BGK times the medium has: each layer's, and across a ramp, which carries the
        upper layer's viscosity, ``1/2 + nu / (n^2 theta_0)`` at its last cell (REF
        Eq. 14), ``(ramp - 1) / ramp`` of the way (the node at its end is the lower
        layer's).
        """
        times = [layer.tau for layer in self.layers]
        if self.ramp:
            upper, lower = self.layers
            n = upper.n + (lower.n - upper.n) * (self.ramp - 1) / self.ramp
            times.append(0.5 + lattice_viscosity(upper) / (n**2 * THETA_0))
        return times

    def rest_density(self) -> torch.Tensor:
        """``rho_0`` of every node in lattice units, ``(1, 1, depth, lateral)``."""
        if self.ramp:
            upper, lower = self.layers
            depth = torch.arange(self.grid[0], dtype=torch.float64)
            first = self.interfaces[0] - self.ramp // 2
            along = ((depth - first) / self.ramp).clamp(0.0, 1.0)
            column = (upper.density + (lower.density - upper.density) * along)[:, None]
        else:
            depth = [self.layer_of(x).density for x in range(self.grid[0])]
            column = torch.tensor(depth, dtype=torch.float64)[:, None]
        return column.expand(*self.grid).reshape(1, 1, *self.grid).clone()


def acoustic_run(problem: AcousticProblem, anchor: Anchor = LATTICE) -> NeurdeRunConfig:
    """
    The case of *problem* written in *anchor*'s units: the grid at its resolution, the
    medium's speeds, densities and viscosities, the sources' amplitudes, places and
    widths, and the wavelet's frequency and delay, each times its factor.

    A physical run validates its units strictly. The equilibrium is the second-order
    polynomial ([@Xiao2025, Eq. 11] with the 1/2 of its Eq. 12).
    """
    ambient = problem.layers[0]
    run_cfg = compose_case(
        BASE_CASE,
        [
            f"case.discretization.spatial.grid=[{problem.grid[0]},{problem.grid[1]}]",
            f"case.discretization.spatial.resolution={anchor.dx!r}",
            f"case.discretization.temporal.grid={problem.steps}",
            f"case.discretization.temporal.resolution={anchor.dt!r}",
            "++case.physics.parameters.kinematic_viscosity="
            f"{lattice_viscosity(ambient) * anchor.viscosity!r}",
            "++case.physics.parameters.reference.density="
            f"{ambient.density * anchor.density!r}",
            *problem.kernel,
        ],
    )
    present(run_cfg.case.equilibrium_closure)["F"] = PolynomialClosure(
        type="polynomial"
    )
    if anchor.system == "lattice":
        run_cfg.case.units = UnitsConfig.model_validate({"system": "lattice"})
    else:
        run_cfg.case.units = UnitsConfig.model_validate(
            {
                "system": anchor.system,
                "characteristic_scales": {"density": anchor.density},
                "validation": "strict",
            }
        )
    parameters = parameters_of(run_cfg, AcousticParameters)
    parameters.p_ref = anchor.p_ref
    if not problem.uniform:
        layers = [
            AcousticLayer(
                fluid_sound_speed=layer.sound_speed * anchor.velocity,
                density=layer.density * anchor.density,
                kinematic_viscosity=lattice_viscosity(layer) * anchor.viscosity,
            )
            for layer in problem.layers
        ]
        interfaces = [x0 * anchor.dx for x0 in problem.interfaces]
        if problem.ramp:
            upper, lower = layers
            middle = upper.model_copy(
                update={
                    "fluid_sound_speed_end": lower.fluid_sound_speed,
                    "density_end": lower.density,
                }
            )
            layers = [upper, middle, lower]
            x0 = problem.interfaces[0]
            interfaces = [
                (x0 - problem.ramp // 2) * anchor.dx,
                (x0 + problem.ramp // 2) * anchor.dx,
            ]
        parameters.medium = AcousticMedium(axis=0, interfaces=interfaces, layers=layers)
    set_multipole_sources(
        run_cfg,
        [
            MultipoleSourceConfig(
                type=source.kind,
                control_id=f"source{index}",
                position=[
                    (source.depth + 0.5) * anchor.dx,  # the middle of the cell
                    (source.lateral + 0.5) * anchor.dx,
                ],
                amplitude=source.amplitude * anchor.amplitude(source.kind),
                width=source.width * anchor.dx,
                direction=list(source.direction) if source.kind == "dipole" else None,
                drive={
                    "gain": {
                        "type": "ricker",
                        "frequency": problem.frequency / anchor.dt,
                        "delay": problem.delay * anchor.dt,
                    }
                },
            )
            for index, source in enumerate(problem.sources)
        ],
    )
    if problem.boundary == "sponge":
        run_cfg.case.boundary_conditions = BoundaryConditions.model_validate(
            {axis: {"low": SPONGE, "high": SPONGE} for axis in ("x", "y")}
        )
    return run_cfg


CONVERGENCE_OFFSETS = ((14, 0), (0, 20), (-15, 15), (10, -24))
"""The convergence problem's receivers at its coarsest level, in cells."""


def convergence_level(
    refinement: int, kind: Literal["monopole", "dipole"] = "monopole"
) -> AcousticProblem:
    """
    One physical problem at ``19 * refinement`` points per wavelength (acoustic
    validation log, H2): every.

    length doubles in cells and every time in steps per refinement, the amplitude (a
    rate) halves, and the viscosity is fixed in physical terms, so ``tau - 1/2`` doubles
    (0.005, 0.01, 0.02; Q of 520 throughout). A record ``i`` of the coarsest level is
    record ``refinement (i + 1) - 1`` of a finer one.
    """
    cells = 128 * refinement
    centre = cells // 2
    return AcousticProblem(
        grid=(cells, cells),
        steps=180 * refinement,
        frequency=0.0305 / refinement,
        sources=(Source(kind, centre, centre, 1.0e-4 / refinement, 2.0 * refinement),),
        receivers=tuple(
            (centre + a * refinement, centre + b * refinement)
            for a, b in CONVERGENCE_OFFSETS
        ),
        layers=(Medium(1.0, 1.0, 0.5 + 0.005 * refinement),),
    )


def measured_pressure(
    problem: AcousticProblem, anchor: Anchor = LATTICE
) -> tuple[BaseSolver, np.ndarray]:
    """
    The built solver of *problem* in *anchor*'s units, and the pressure it records at
    the receivers, ``(steps, receivers)`` in the case's units: record ``i`` is the field
    after ``i + 1`` steps.

    The run starts at rest, from ``rho_0(x)``, no flow and the lattice's
    temperature, each stated in the case's units.
    """
    solver, _ = build_solver(acoustic_run(problem, anchor))
    out = rollout_from_observables(
        solver,
        state_at_rest(problem, anchor),
        steps=problem.steps,
        record_observables=["pressure"],
        record_mesoscopic=["pressure"],
    )
    pressure = out["pressure"][0, 0].double().numpy()
    return solver, np.stack([pressure[:, d, y] for d, y in problem.receivers], axis=1)


def exact_layer(layer: Medium, anchor: Anchor = LATTICE) -> Layer:
    """The Kelvin-Voigt layer a BGK layer represents, in *anchor*'s units."""
    return Layer.relaxing(
        layer.sound_speed * anchor.velocity,
        layer.density * anchor.density,
        layer.tau,
        anchor.dt,
    )


def source_emitters(
    problem: AcousticProblem, source: Source, anchor: Anchor = LATTICE
) -> list[Emitter]:
    """
    The emitters of one of *problem*'s sources in the exact reference, in *anchor*'s
    units: its Gaussian on the nodes out to `SOURCE_REACH` widths, weighted by the
    pressure per density of its layer, the wavelet a step ahead (record ``i`` is time
    ``i + 1``), and for a monopole the viscous drive the BGK mass source also delivers.

    Only the nodes of the grid are kept: the forcing law evaluates a Gaussian on every
    node and wraps none of it, so on a strip narrower than the source (periodic across,
    `exact_pressure`'s *lateral_period*) the reference holds the same field.
    """
    layer = exact_layer(problem.layer_of(source.depth), anchor)
    reach = math.ceil(SOURCE_REACH * source.width)
    amplitude = source.amplitude * anchor.amplitude(source.kind)
    frequency = problem.frequency / anchor.dt
    if source.kind == "monopole":
        emitters = viscous_monopole(
            source.depth,
            frequency,
            amplitude=amplitude,
            width=source.width,
            layer=layer,
            reach=reach,
            lateral=source.lateral,
            shift=-anchor.dt,
            dx=anchor.dx,
            periods=problem.lead,
        )
    else:
        wavelet, _ = ricker(frequency, problem.lead)
        base = gaussian_monopole(
            source.depth,
            lambda t: wavelet(t + anchor.dt),
            amplitude=amplitude,
            width=source.width,
            reach=reach,
            lateral=source.lateral,
            layer=layer,
        )
        emitters = [
            dataclasses.replace(base, kind="dipole", direction=source.direction)
        ]
    on_grid = [
        (emitter.depth >= 0)
        & (emitter.depth < problem.grid[0])
        & (emitter.lateral >= 0)
        & (emitter.lateral < problem.grid[1])
        for emitter in emitters
    ]
    return [
        dataclasses.replace(
            emitter,
            depth=emitter.depth[keep],
            lateral=emitter.lateral[keep],
            weight=emitter.weight[keep],
        )
        for emitter, keep in zip(emitters, on_grid, strict=True)
    ]


def exact_pressure(
    problem: AcousticProblem,
    anchor: Anchor = LATTICE,
    *,
    lateral_period: int | None = None,
) -> np.ndarray:
    """
    The exact pressure of *problem* at its receivers, ``(steps, receivers)`` in
    *anchor*'s units, at the records' clock.

    Two layers at most (one interface); *lateral_period* makes the reference periodic
    across, as a strip is.
    """
    if len(problem.layers) > 2:
        raise ValueError("the exact reference has one interface at most")
    top = exact_layer(problem.layers[0], anchor)
    interface = (
        None
        if not problem.interfaces
        else Interface(
            problem.interfaces[0] - 0.5, exact_layer(problem.layers[1], anchor)
        )
    )
    return (
        solve(
            LayeredHalfSpace(top, interface),
            [
                emitter
                for source in problem.sources
                for emitter in source_emitters(problem, source, anchor)
            ],
            shape=problem.grid,
            dx=anchor.dx,
            dt=anchor.dt,
            steps=problem.steps,
            receivers=list(problem.receivers),
            lateral_period=lateral_period,
        )
        .receivers.double()
        .numpy()
    )


def clean_records(
    problem: AcousticProblem, *, depth_period: bool = True, lateral_period: bool = True
) -> int:
    """
    How many records hold no arrival the reference does not model (REF Eq.

    20): a source's
    image across a periodic axis, from where the wavelet first reaches ``1e-6`` of its
    peak and the source's edge, at the fastest layer's speed. A layered box periodic along
    the depth also meets its upper layer again at the wrap, which is the same image path.
    """
    fastest = SOUND_SPEED * max(layer.n for layer in problem.layers)
    onset = problem.delay - ONSET / problem.frequency
    last = problem.steps
    for source in problem.sources:
        for depth, lateral in problem.receivers:
            paths = []
            if depth_period:
                paths.append(problem.grid[0] - abs(depth - source.depth))
            if lateral_period:
                paths.append(problem.grid[1] - abs(lateral - source.lateral))
            for path in paths:
                arrival = onset + (path - SOURCE_REACH * source.width) / fastest
                last = min(last, math.floor(arrival) - 1)
    return last


@dataclass(frozen=True, slots=True)
class Comparison:
    """A measured series against the exact one, both ``(steps, receivers)``."""

    rel_l2: float
    """``|m - e| / |e|`` over every receiver and record."""
    gain: float
    """``<m, e> / <e, e>``: the amplitude the measurement carries."""
    shift: float
    """The measurement's first-order delay behind the exact series, in records."""
    peak: float
    """``max |m - e| / max |e|``: the maximum relative error of [@Xia2022, Table 2]."""


def compare(measured: np.ndarray, exact: np.ndarray) -> Comparison:
    """*measured* against *exact*: the relative error, the gain, the delay and the
    peak."""
    rate = np.gradient(exact, axis=0)
    difference = measured - exact
    return Comparison(
        rel_l2=float(np.linalg.norm(difference) / np.linalg.norm(exact)),
        gain=float((measured * exact).sum() / (exact * exact).sum()),
        shift=float(-(difference * rate).sum() / (rate * rate).sum()),
        peak=float(np.abs(difference).max() / np.abs(exact).max()),
    )


@dataclass(frozen=True, slots=True)
class Richardson:
    """
    Three resolutions of one problem, coarse to fine.

    The method is [@Roache1994, Eqs. 3-4].
    """

    order: float
    """``log2(|p0 - p1| / |p1 - p2|)``: the observed order of convergence."""
    extrapolated_error: float
    """``|p_ext - exact| / |exact|`` of ``p_ext = p2 + (p2 - p1) / (2^order - 1)``."""
    gci: float
    """``1.25 |p2 - p1| / |p2| / (2^order - 1)``: the grid convergence index of the finest
    level, with the three-grid safety factor [@Celik2008]."""


def richardson(levels: Sequence[np.ndarray], exact: np.ndarray) -> Richardson:
    """The observed order and the extrapolated error of three aligned *levels*."""
    coarse, middle, fine = levels
    order = math.log2(np.linalg.norm(coarse - middle) / np.linalg.norm(middle - fine))
    ratio = 2.0**order - 1.0
    extrapolated = fine + (fine - middle) / ratio
    return Richardson(
        order=order,
        extrapolated_error=float(
            np.linalg.norm(extrapolated - exact) / np.linalg.norm(exact)
        ),
        gci=float(1.25 * np.linalg.norm(fine - middle) / np.linalg.norm(fine) / ratio),
    )


def readback(
    solver: BaseSolver, problem: AcousticProblem, anchor: Anchor = LATTICE
) -> dict[str, tuple[float, float]]:
    """
    What *solver*, built for *problem* in *anchor*'s units, holds against what the
    problem states, as ``name: (held, stated)`` pairs (REF §6 items 1-9): the conversion
    factors, the factor of every acoustic name in the unit table and the temperature's,
    the relaxation time, the parameters, the link scale of each layer, the interfaces,
    every node's link scale, rest density and viscosity against its layer's (a medium
    without a ramp), the sources in solver units, the populations a run seeds from its
    state at rest (`seeded_state`), and the gain a few steps in.

    The stated side is this module's own arithmetic.
    """
    context = solver.context
    conversion = context.units.conversion
    factors = {
        name: entry.factor
        for name, entry in context.units.items()
        if entry.factor is not None
    }
    pairs: dict[str, tuple[float, float]] = {
        "C_x": (conversion.C_x, anchor.dx),
        "C_t": (conversion.C_t, anchor.dt),
        "C_rho": (conversion.C_rho, anchor.density),
        "C_u": (conversion.C_u, anchor.velocity),
        "C_nu": (conversion.C_nu, anchor.viscosity),
        "C_p": (conversion.C_p, anchor.pressure),
        "factor density": (factors["density"], anchor.density),
        "factor velocity": (factors["velocity"], anchor.velocity),
        "factor pressure": (factors["pressure"], anchor.pressure),
        "factor kinematic_viscosity": (
            factors["kinematic_viscosity"],
            anchor.viscosity,
        ),
        "factor q": (factors["q"], anchor.amplitude("monopole")),
        "factor F_src": (factors["F_src"], anchor.amplitude("dipole")),
        "factor source_position": (factors["source_position"], anchor.dx),
        "factor source_width": (factors["source_width"], anchor.dx),
        "factor interface_position": (factors["interface_position"], anchor.dx),
        "factor temperature": (factors["temperature"], anchor.temperature),
        "least relaxation time": (
            float(kinetic_solver_of(solver).physics.get_collision_time_scale().amin()),
            min(problem.time_scales()),
        ),
    }
    law = kinetic_solver_of(solver).forcing_term
    assert isinstance(law, MultipoleSourcesLaw)
    with solver_units(solver):
        parameters = context.solver_physics_parameters()
        assert isinstance(parameters, AcousticPhysicsParameters)
        ambient = problem.layers[0]
        pairs["reference density"] = (
            float(parameters.reference.density),
            ambient.density,
        )
        pairs["kinematic viscosity"] = (
            float(present(parameters.kinematic_viscosity)),
            lattice_viscosity(ambient),
        )
        for index, (held, stated) in enumerate(
            zip(law.current_sources, problem.sources, strict=True)
        ):
            pairs[f"source {index} amplitude"] = (held.amplitude, stated.amplitude)
            pairs[f"source {index} width"] = (held.width, stated.width)
            pairs[f"source {index} depth"] = (held.position[0] - 0.5, stated.depth)
            pairs[f"source {index} lateral"] = (held.position[1] - 0.5, stated.lateral)
        if not problem.uniform:
            speeds = parameters.layer_fluid_sound_speed
            assert speeds is not None and parameters.interfaces is not None
            for index, layer in enumerate(problem.layers):
                held_n = float(speeds[index if not problem.ramp else 2 * index])
                pairs[f"layer {index} n"] = (
                    held_n / float(parameters.fluid_sound_speed),
                    layer.n,
                )
            if not problem.ramp:
                for index, x0 in enumerate(problem.interfaces):
                    pairs[f"interface {index}"] = (
                        float(parameters.interfaces[index]),
                        x0,
                    )
                frame = context.grid.link_frame
                assert frame.scale is not None
                medium = narrow(kinetic_solver_of(solver).physics, Acoustic).medium
                assert medium is not None
                profile = medium.profile
                stated_n = [problem.layer_of(x).n for x in range(problem.grid[0])]
                ratio = profile(frame.scale) / torch.tensor(
                    stated_n, dtype=torch.float64
                )
                pairs["link scale over its node's layer's, largest"] = (
                    float(ratio.max()),
                    1.0,
                )
                pairs["link scale over its node's layer's, smallest"] = (
                    float(ratio.min()),
                    1.0,
                )
                stated_density = problem.rest_density()[0, 0, :, 0]
                stated_nu = torch.tensor(
                    [
                        lattice_viscosity(problem.layer_of(x))
                        for x in range(problem.grid[0])
                    ],
                    dtype=torch.float64,
                )
                stated_tau = torch.tensor(
                    [problem.layer_of(x).tau for x in range(problem.grid[0])],
                    dtype=torch.float64,
                )
                for name, held, stated in (
                    ("rest density", medium.density, stated_density),
                    ("kinematic viscosity", medium.kinematic_viscosity, stated_nu),
                    (
                        "relaxation time",
                        kinetic_solver_of(solver)
                        .physics.get_collision_time_scale()
                        .expand_as(medium.density),
                        stated_tau,
                    ),
                ):
                    over = profile(held) / stated
                    pairs[f"{name} over its node's layer's, largest"] = (
                        float(over.max()),
                        1.0,
                    )
                    pairs[f"{name} over its node's layer's, smallest"] = (
                        float(over.min()),
                        1.0,
                    )
    pairs.update(seeded_state(solver, problem, anchor))
    assert solver.runtime_control is not None
    track = solver.runtime_control.tracks["source0.gain"]
    wavelet, _ = ricker(problem.frequency, problem.lead)
    for step in (0, round(problem.delay), problem.steps // 2):
        pairs[f"gain at step {step}"] = (
            narrow(track.value(t=step * anchor.dt, accepted_step=step), float),
            float(wavelet(torch.tensor([float(step)], dtype=torch.float64))[0]),
        )
    return pairs


def state_at_rest(
    problem: AcousticProblem, anchor: Anchor = LATTICE
) -> dict[str, torch.Tensor]:
    """*problem*'s medium at rest in *anchor*'s units: ``rho_0(x)``, no flow and the
    lattice's temperature, each times its factor (the start of `measured_pressure`)."""
    return {
        "density": problem.rest_density() * anchor.density,
        "velocity": torch.zeros(1, 2, *problem.grid, dtype=torch.float64),
        "temperature": torch.full(
            (1, 1, *problem.grid), THETA_0 * anchor.temperature, dtype=torch.float64
        ),
    }


def seeded_state(
    solver: BaseSolver, problem: AcousticProblem, anchor: Anchor = LATTICE
) -> dict[str, tuple[float, float]]:
    """
    The state the populations *solver* seeds from `state_at_rest` report (REF §6 item
    9), as ``name: (held, stated)`` pairs over every node: the density is ``rho_0(x)``,
    the momentum is zero (stated as one plus its largest size over the density) and the
    second moment over the density is ``theta_0``, in the solver's units.

    The populations hold the state less the half step of the sources
    (``half_step_moments``), so the density and the momentum are read with it; the second
    moment over the population sum stays ``theta_0`` whatever the source. The seed is the
    equilibrium of the state (``settle=False``): the consistent start adds the stress of
    the source's first step, 1.6e-6 of ``theta_0``, which is a property of the step and
    not of the unit conversion that this reads back.
    """
    solver = kinetic_solver_of(solver)
    with torch.no_grad():
        fields = solver.make_fields(
            observables=solver.to_solver_units(state_at_rest(problem, anchor)),
            units="lattice",
        )
        populations = solver.seed_populations_from_observables(
            fields, settle=False
        ).dists["F"]
    links = solver.lattice.velocities.to(populations)
    physics = solver.physics
    reported = physics.half_step_moments(fields, physics.moments(fields.dists))
    mass = reported[solver.physics.populations.mass_observable][:, 0]
    momentum = reported["momentum_density"]
    variance = torch.einsum(
        "bq...,q->b...", populations, links[:, 0] ** 2
    ) / populations.sum(dim=1)
    density = mass / problem.rest_density()[:, 0]
    return {
        "seeded density over rest, largest": (float(density.max()), 1.0),
        "seeded density over rest, smallest": (float(density.min()), 1.0),
        "seeded momentum over density, largest, plus one": (
            1.0 + float((momentum.abs() / mass[:, None]).max()),
            1.0,
        ),
        "seeded variance over theta_0, largest": (float(variance.max()) / THETA_0, 1.0),
        "seeded variance over theta_0, smallest": (
            float(variance.min()) / THETA_0,
            1.0,
        ),
    }


def fdtd_pressure(problem: AcousticProblem) -> np.ndarray:
    """
    The finite-difference pressure of *problem*'s monopoles at its receivers, ``(steps,
    receivers)`` in lattice units at the records' clock
    (`neurde.reference.acoustic.fdtd`:

    second order, constant density, Kelvin-Voigt with ``eta = 2 nu`` of each cell). The
    oracle of a medium the exact reference has none for: a ramp, which carries the upper
    layer's viscosity as the case's middle layer does. Its edges are zero walls, so
    *problem*'s receivers must hear none within its steps.
    """
    if len({layer.density for layer in problem.layers}) != 1:
        raise ValueError("the finite-difference reference has a constant density")
    depth = torch.arange(problem.grid[0], dtype=torch.float64)
    upper, lower = problem.layers[0], problem.layers[-1]
    x0 = problem.interfaces[0] if problem.interfaces else problem.grid[0]
    along = (
        ((depth - (x0 - problem.ramp // 2)) / problem.ramp).clamp(0.0, 1.0)
        if problem.ramp
        else (depth >= x0).double()
    )
    n = upper.n + (lower.n - upper.n) * along
    below = depth >= (x0 + problem.ramp // 2 if problem.ramp else x0)
    nu = torch.where(below, lattice_viscosity(lower), lattice_viscosity(upper))
    sound_speed = (n * SOUND_SPEED)[:, None].expand(*problem.grid).contiguous()
    viscosity = (2.0 * nu)[:, None].expand(*problem.grid)
    wavelet, _ = ricker(problem.frequency, problem.lead)
    emitters = [
        gaussian_monopole(
            source.depth,
            wavelet,
            amplitude=source.amplitude,
            width=source.width,
            reach=math.ceil(SOURCE_REACH * source.width),
            lateral=source.lateral,
            layer=exact_layer(problem.layer_of(source.depth)),
        )
        for source in problem.sources
    ]
    if len(emitters) != 1 or problem.sources[0].kind != "monopole":
        raise ValueError("the finite-difference reference drives one monopole")
    field = fdtd(
        sound_speed,
        viscosity.contiguous(),
        emitters[0],
        steps=problem.steps + 1,
        frame_steps=list(range(1, problem.steps + 1)),
    ).pressure.numpy()
    return np.stack([field[:, d, y] for d, y in problem.receivers], axis=1)
