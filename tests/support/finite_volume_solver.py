# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Finite-volume solver / finite-volume solver helpers for tests: trial driving, face stencils and the few internals a test
legitimately needs.

Cases come from `tests.support.solvers` (`solver_for("sod/default", ...)`,
`fresh_solver_for("testing/finite_volume_2d_uniform", ...)`); this module only holds what
those do not give: the clock a manual trial needs, one trial through the shared
`KineticSolver.trial`, the face-adjacent slice of an observable, and typed accessors
onto solver internals (each one says why it exists — tests/README.md rule 3).

Every helper takes the `FiniteVolumeSolver`; `finite_volume_solver` narrows the solver that the factories
return to it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, cast

import torch
from neurde.config.common.boundary_conditions import FaceSpec
from neurde.config.physics.compressible_fluids import CompressibleFluidsParameters
from neurde.fields import Fields
from neurde.lattice.lattice import Lattice
from neurde.simulation.access import kinetic_solver_of
from neurde.simulation.clock import start_clock
from neurde.solver.base import BaseSolver
from neurde.solver.finite_volume.forcing.staged import StagedForce
from neurde.solver.finite_volume.forcing.staging import stage_with_centering
from neurde.solver.finite_volume.solver import FiniteVolumeSolver
from neurde.solver.finite_volume.timestepping.backup import TrialBackup
from neurde.solver.finite_volume.transport.dugks.face_axis import FaceAxis
from neurde.solver.finite_volume.transport.dugks.face_pass import (
    FacePass,
    FacePassContext,
    forcing,
    predictor,
)
from neurde.solver.finite_volume.transport.dugks.face_pass.stencil import (
    build_face_stencil,
)
from neurde.solver.finite_volume.transport.dugks.face_stencil import FacePassStencil
from neurde.solver.finite_volume.transport.dugks.transport import DugksTransport
from neurde.solver.finite_volume.transport.ghosts import DomainEdges
from neurde.utils.layout import SPATIAL_AXIS_NAMES, spatial_axis
from tests.support.cases import (
    SI_DENSITY,
    SI_LENGTH,
    SI_TIME,
    SOD_EOS_TEMPERATURE_SCALE,
    compose_case,
)
from tests.support.forcing_probe import UniformCellState, uniform_equilibrium_cell
from tests.support.unit_cases import anchor_factors

Tensor = torch.Tensor


def face_axis(
    *,
    spatial_dim: int,
    velocity_dim: int,
    normal_axis: int,
    spacing: float = 1.0,
    tangent_spacings: tuple[float, ...] | None = None,
    axis_label: str | None = None,
) -> FaceAxis:
    """A face axis from dimensions alone: a kernel test without a live grid."""
    if tangent_spacings is None:
        tangent_spacings = (1.0,) * (spatial_dim - 1)
    if axis_label is None:
        axis_label = (
            SPATIAL_AXIS_NAMES[normal_axis]
            if normal_axis < len(SPATIAL_AXIS_NAMES)
            else f"x{normal_axis}"
        )
    return FaceAxis(
        spatial_dim=spatial_dim,
        velocity_dim=velocity_dim,
        normal_axis=normal_axis,
        storage_normal_dim=normal_axis - spatial_dim,
        spacing=spacing,
        tangent_spacings=tangent_spacings,
        axis_label=axis_label,
    )


def finite_volume_solver(solver: BaseSolver) -> FiniteVolumeSolver:
    """The `FiniteVolumeSolver` inside a host *solver* built from a ``finite_volume`` case."""
    solver = kinetic_solver_of(solver)
    if not isinstance(solver, FiniteVolumeSolver):
        raise TypeError(f"expected a FiniteVolumeSolver, got {type(solver).__name__}")
    return solver


# --------------------------------------------------------------------------- #
# Driving a trial by hand
# --------------------------------------------------------------------------- #


def edges_of(
    solver: FiniteVolumeSolver, fields: Fields, *, radius: int = 2
) -> DomainEdges:
    """The cells past the faces of the domain and the walls, as a transport builds them
    at the start of a step of the solver (a test of the limiter begins one with
    them)."""
    return DomainEdges.build(
        kinetics=solver.kinetics,
        frames=solver.frames,
        grid=solver.context.grid,
        boundary=solver.boundary,
        radius=radius,
        time=0.0,
        dt=0.0,
        walls=solver.obstacles.walls,
    )


def ensure_trial_clock(solver: FiniteVolumeSolver, fields: Fields) -> None:
    """Give *fields* the clock a rollout entry would start, if it has none."""
    if "time" not in fields.observables:
        start_clock(
            fields.observables,
            index=0,
            dt=0.0,
            dtype=solver.numeric.dtype,
            device=solver.numeric.device,
        )


def prepare_trial_dt(solver: FiniteVolumeSolver, fields: Fields) -> None:
    """Start *fields*' clock and set this trial's CFL step, before a manual trial."""
    ensure_trial_clock(solver, fields)
    solver.step_policy.set_trial_dt(
        float(solver.step_policy.compute_dt(observables=fields.observables)),
        like=fields.observables["density"],
    )


def invoke_step(
    solver: FiniteVolumeSolver, fields: Fields, *, max_dt: float | None = None
) -> tuple[Fields, bool]:
    """
    One trial through the shared ``KineticSolver.trial``: ``(fields, accepted)``.

    *fields* are cloned and given a clock; *max_dt*, when set, caps the time-stepping
    policy's step for this trial.
    """
    fields = fields.clone()
    ensure_trial_clock(solver, fields)
    if max_dt is not None:
        solver.step_policy.step_max_dt = max_dt
    accepted, fields = solver.trial(fields)
    return fields, accepted


def run_through_refusals(
    solver: FiniteVolumeSolver,
    fields: Fields,
    steps: int,
    *,
    most_refusals: int = 50,
) -> tuple[int, Fields]:
    """
    Take *steps* accepted steps, and retry a refused trial as the run loop does.

    A refused trial restores its backup and halves the CFL number. Which trial the
    rounding of a front refuses differs from one CPU to another, so a run over a front
    that the limiter keeps in the set counts its accepted steps and bounds its refusals.

    Args:
        solver: The solver.
        fields: The carrier at the start.
        steps: The accepted steps to take.
        most_refusals: The refused trials after which the run stops.

    Returns:
        The accepted steps, which is *steps* unless the refusals ran out, and the carrier.
    """
    accepted = refused = 0
    with torch.no_grad():
        while accepted < steps and refused <= most_refusals:
            fields, kept = invoke_step(solver, fields)
            accepted, refused = accepted + kept, refused + (not kept)
    return accepted, fields


def single_cell_fields(
    density: float,
    temperature: float,
    speed: float,
    *,
    dtype: torch.dtype,
    populations: tuple[float, float] | None = None,
) -> Fields:
    """
    A carrier holding one cell's observables: density, temperature and ``u = (speed, 0)``.

    For a test of what the time-stepping policy makes of a single state (is it a bad one?)
    where no case's initial condition holds it. *populations*, when given, adds an
    ``ft`` / ``gt`` of four links each, filled with those two values.
    """
    dists = (
        {
            "ft": torch.full((1, 4, 1), populations[0], dtype=dtype),
            "gt": torch.full((1, 4, 1), populations[1], dtype=dtype),
        }
        if populations is not None
        else {}
    )
    return Fields.build(
        catalog=None,
        dists=dists,
        observables={
            "density": torch.tensor([[[density]]], dtype=dtype),
            "temperature": torch.tensor([[[temperature]]], dtype=dtype),
            "velocity": torch.tensor([[[speed], [0.0]]], dtype=dtype),
        },
    )


# --------------------------------------------------------------------------- #
# Face slices and stencils
# --------------------------------------------------------------------------- #


def adjacent_face_observables(
    observables: Mapping[str, Tensor], face: FaceSpec
) -> dict[str, Tensor]:
    """
    The density, velocity and temperature on the cell column (plane) next to *face*.

    Slices full-domain ``(B, C, *spatial)`` observables to the one cell layer adjacent to
    the boundary on the normal axis, as the ghost-state builders are handed it.
    """
    rho = observables["density"]
    spatial_ndim = rho.ndim - 2
    if face.axis < 0 or face.axis >= spatial_ndim:
        raise ValueError(
            f"face.axis={face.axis} out of range for spatial_ndim={spatial_ndim}"
        )
    normal_dim = spatial_axis(spatial_ndim - 1 - face.axis)
    index = [slice(None)] * rho.ndim
    index[normal_dim] = slice(0, 1) if face.side == "low" else slice(-1, None)
    return {
        key: observables[key][tuple(index)].clone()
        for key in ("density", "velocity", "temperature")
    }


def face_pass_of(solver: FiniteVolumeSolver) -> FacePass:
    """The finite-volume face pass of a solver that steps on the DUGKS transport."""
    assert isinstance(solver.transport, DugksTransport)
    return solver.transport.face_pass


def build_2d_face_pass_stencil(
    solver: FiniteVolumeSolver,
    *,
    spatial_axis: int,
    observables: Mapping[str, Tensor],
    bar_plus: Mapping[str, Tensor],
) -> FacePassStencil:
    """
    The face-pass stencil of *spatial_axis* that the production face pass assembles.

    Delegates to ``face_pass.stencil.build_face_stencil`` (normal ghosts, tangent splits)
    so a test of what the face pass does with a stencil reads the stencil the face pass
    builds rather than a copy that can drift. *observables* must carry the clock
    (``time``) when the axis' boundary needs it; *bar_plus* are the bar-plus
    populations (by label) the collide stage leaves in the step scratch.
    """
    return face_stencil(
        solver,
        spatial_axis,
        Fields.ephemeral(observables=dict(observables)),
        bar_plus=bar_plus,
    )


def face_stencil(
    solver: FiniteVolumeSolver,
    axis: int,
    fields: Fields,
    *,
    bar_plus: Mapping[str, Tensor],
) -> FacePassStencil:
    """
    The face-pass stencil of spatial *axis* over *fields*, as the face pass builds it.

    ``build_face_stencil`` is the one place that pairs a face's normal
    ghosts and tangent splits with its boundary conditions, velocity components and
    spacings; a test of that pairing in 3-D (the tangent order) reads the stencil it
    returns. *bar_plus* are the bar-plus populations by label, ``(1, Q, *spatial)``.
    """
    return build_face_stencil(
        FaceAxis.from_grid(
            solver.context.grid, normal_axis=axis, velocity_dim=int(solver.lattice.D)
        ),
        bar_plus,
        fields,
        numeric=solver.numeric,
        kinetics=solver.kinetics,
        grid=solver.context.grid,
        boundary=solver.boundary,
        dt=solver.work.require_dt(),
        radius=face_pass_of(solver).reconstruction.radius,
        walls=solver.obstacles.walls,
        flags=face_pass_of(solver).donor_flags(fields, solver.boundary),
    )


# --------------------------------------------------------------------------- #
# Accessors onto internals
# --------------------------------------------------------------------------- #


def face_staged_force(
    solver: FiniteVolumeSolver, *, spatial_axis: int = 0
) -> StagedForce | None:
    """The sources the step staged, averaged to the faces of *spatial_axis* (face-
    canonical layout), as the face pass reads them."""
    return forcing.face_staged_force(
        FaceAxis.from_grid(
            solver.context.grid,
            normal_axis=spatial_axis,
            velocity_dim=int(solver.lattice.D),
        ),
        solver.staged_force(),
        solver.boundary,
        solver.kinetics,
    )


def sinusoidal_x_force(solver: FiniteVolumeSolver, amplitude: float) -> float:
    """
    Make the solver's momentum force ``amplitude * sin(k x)`` along ``x`` (a constant
    law, rescaled), and return the wave number ``k`` of one period over the domain.

    No forcing law varies in space on its own; a standing wave in a periodic box is the
    one case with a closed-form linear response.
    """
    law = solver.forcing_term
    if law is None:
        raise ValueError("the case staged no forcing law")
    wavenumber = 2.0 * math.pi / solver.context.grid.lengths[0]
    centers = solver.context.grid.cell_centers(
        0, device=solver.numeric.device, dtype=solver.numeric.dtype
    )
    profile = (amplitude * torch.sin(wavenumber * centers)).view(
        1, 1, -1, *([1] * (int(solver.context.grid.D) - 1))
    )
    constant = law.calculate_sources

    def calculate_sources(observables, *, dt, step, state):
        sources, carry = constant(observables, dt=dt, step=step, state=state)
        sources["momentum"] = sources["momentum"] * profile
        return sources, carry

    cast(Any, law).calculate_sources = calculate_sources
    return wavenumber


def initial_face_predictor(
    solver: FiniteVolumeSolver, stencil: FacePassStencil
) -> tuple[Tensor, Tensor]:
    """
    The ``(u, T)`` a face pass starts its frame from, per the solver's policy.

    The seed method, the temperature averaging and the pinned velocity channels come
    from the composed policy; a test of that wiring needs the solver's own seed.
    """
    return predictor.initial_face_predictor(
        stencil,
        float(solver.context.grid.spacings[0]),
        config=face_pass_of(solver).config,
        numeric=solver.numeric,
        kinetics=solver.kinetics,
        frames=solver.frames,
        limit=face_pass_of(solver).limiter.limit,
    )


def staged_face_pass_stencil(
    solver: FiniteVolumeSolver, fields: Fields, *, spatial_axis: int = 0
) -> FacePassStencil:
    """
    The face stencil of *spatial_axis* after the collide stage of a trial on *fields*.

    Starts the trial's clock and CFL step, collides (which stages the bar-plus
    populations on the step scratch), and builds the stencil the face pass would read.
    *fields* is advanced by the collide: pass a clone to keep the original.
    """
    prepare_trial_dt(solver, fields)
    solver.collide(fields)
    scratch = solver.work.require_scratch()
    assert scratch.prepared is not None
    return build_2d_face_pass_stencil(
        solver,
        spatial_axis=spatial_axis,
        observables=fields.observables,
        bar_plus=scratch.prepared,
    )


def face_pass_context(
    solver: FiniteVolumeSolver,
    stencil: FacePassStencil,
    *,
    spatial_axis: int = 0,
) -> FacePassContext:
    """
    The context of one face pass over *stencil*, as the solver's face pass gives it.

    The face geometry comes from the grid, the numerical policy from the face pass, and
    the step is the trial's.
    """
    return face_pass_of(solver).context(
        FaceAxis.from_grid(
            solver.context.grid,
            normal_axis=spatial_axis,
            velocity_dim=int(solver.lattice.D),
        ),
        stencil,
        step_dt=torch.as_tensor(
            solver.step_policy.trial_dt,
            device=solver.numeric.device,
            dtype=solver.numeric.dtype,
        ),
    )


def uniform_energy_forcing_overrides(
    rate: float = 0.02, *, centering: str | None = None
) -> tuple[str, ...]:
    """
    Overrides that give a case a uniform energy source.

    The forcing term rides on ``case.physics``; ``++`` adds it to a case that authors
    none. *centering* sets how the force is centered in time over a step (the case's own
    default when ``None``).
    """
    overrides = (
        "++case.physics.forcing_term.type=uniform_energy",
        f"++case.physics.forcing_term.rate={rate}",
    )
    if centering is not None:
        overrides += (f"++case.physics.forcing_term.force_centering={centering}",)
    return overrides


def force_corrector_backup(solver: FiniteVolumeSolver) -> TrialBackup | None:
    """
    The checkpoint a trapezoid-corrector step stages before its predictor, or ``None``.

    The corrector re-evaluates the force on post-step observables and restores the pre-
    step state it snapshotted here; no public reader exists, and that the snapshot
    exists after the pre-step staging is what a test of the staging pins.
    """
    return solver.force_corrector_backup


def uniform_gas_cell(
    lattice: Lattice,
    *,
    cv: float,
    temperature: float = 0.6,
    shape: tuple[int, int] = (4, 4),
) -> UniformCellState:
    """
    A uniform gas at rest, ``rho = 1`` at *temperature*, in equilibrium on *lattice*.

    The populations ``f`` / ``g`` and observables a force-source kernel is applied to, with
    heat capacity *cv* and the lattice's own dimension.
    """
    return uniform_equilibrium_cell(
        lattice=lattice,
        spatial_shape=shape,
        Cv=cv,
        lattice_D=float(lattice.D),
        temperature_value=temperature,
    )


def stage_momentum_grid_sources(
    solver: FiniteVolumeSolver, fields: Fields, merged: dict[str, Tensor], *, dt: float
) -> bool:
    """Stage the momentum application of the *merged* sources, uncentered."""
    return stage_with_centering(
        solver,
        fields,
        merged,
        ctx=solver.force_applicator.build_context(dt=dt, centering="explicit"),
    )


def cell_centers_1d(x_min: float, x_max: float, nx: int) -> torch.Tensor:
    """The cell centres of a finite-volume axis of *nx* cells over ``[x_min,
    x_max]``."""
    half = 0.5 * (x_max - x_min) / nx
    return torch.linspace(
        x_min + half, x_max - half, nx, device=torch.device("cpu"), dtype=torch.float64
    )


SOD_GRID = "case.discretization.spatial.grid=[32]"
SOD_END_TIME = 0.02
SOD_INLET_STATE = (2.0, 0.3, 0.4)
"""``(rho, u, p)`` an inlet face holds that is not the tube's left: it drives a flow."""


def sod_overrides(system: str, *, inlet: bool = False) -> tuple[str, ...]:
    """
    The overrides that write the Sod tube in *system* (``"lattice"`` or ``"SI"``).

    ``"SI"`` rewrites every number the lattice case writes (the states, the viscosity,
    the gas constant, the length, the end time and the face state) by the anchor's
    factors and states the scales that give them back, so it is the same problem.
    *inlet* drives the left face with ``SOD_INLET_STATE``.
    """
    overrides = [SOD_GRID, f"case.discretization.temporal.length={SOD_END_TIME}"]
    factors = anchor_factors("SI", 1, temperature_scale=SOD_EOS_TEMPERATURE_SCALE)
    if system == "SI":
        base = compose_case("sod/default")
        initial = base.case.initial_conditions
        parameters = base.case.physics.parameters
        assert initial is not None and initial.model_extra is not None
        assert isinstance(parameters, CompressibleFluidsParameters)
        assert parameters.dynamic_viscosity is not None
        left, right = initial.model_extra["left"], initial.model_extra["right"]
        overrides = [
            SOD_GRID,
            "case.initial_conditions.left="
            f"{{density: {left['density'] * factors['density']!r}, "
            f"pressure: {left['pressure'] * factors['pressure']!r}}}",
            "case.initial_conditions.right="
            f"{{density: {right['density'] * factors['density']!r}, "
            f"pressure: {right['pressure'] * factors['pressure']!r}}}",
            "case.physics.parameters.dynamic_viscosity="
            f"{parameters.dynamic_viscosity * factors['dynamic_viscosity']!r}",
            f"+case.physics.parameters.R_specific={factors['R_specific']!r}",
            f"case.discretization.spatial.length=[{SI_LENGTH!r}]",
            f"case.discretization.temporal.length={SOD_END_TIME * SI_TIME!r}",
            "case.units={system: SI, characteristic_scales: "
            f"{{density: {SI_DENSITY!r}, temperature: {SOD_EOS_TEMPERATURE_SCALE!r}, "
            f"length: {SI_LENGTH!r}, time: {SI_TIME!r}}}}}",
        ]
    if inlet:
        state = [
            SOD_INLET_STATE[0] * (factors["density"] if system == "SI" else 1.0),
            SOD_INLET_STATE[1] * (factors["velocity"] if system == "SI" else 1.0),
            SOD_INLET_STATE[2] * (factors["pressure"] if system == "SI" else 1.0),
        ]
        overrides.append(
            f"case.boundary_conditions.x.low={{type: inlet, state: {state}}}"
        )
    return tuple(overrides)
