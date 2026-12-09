# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Initial states of the Klass thermal CBC benchmarks.

The paper is [@Klass2024]. Its states, in [@Klass2024, Sec. 4], are a thermal step, a
propagating vortex and an angular wave. The file adapts them to the D2Q9 ``F`` and ``G`` thermal
path of Neurde.

The loader reads the initializers of the ``lodi`` cases from this file. The three states
share one parameters hook, so that the freestream of each case closes the same way.

The paper uses ``T0 = 1`` on multi-speed stencils. The YAML cases use ``T0 = 0.2``, the
stable range of D2Q9 with the Levermore closure. They keep the relative amplitudes
``dT / T0``. The coordinates of the paper are read as positions in the box, as cell
centres at a fraction of the way across. Every case reads them so. The Mach number uses
the stencil sound speed ``c_s = 1 / sqrt(3)``, as the D2Q9 and Kn definition of the
paper does. The CBC acoustics still use the thermodynamic speed ``sqrt(gamma T)``.
"""

from __future__ import annotations

import math

import torch
from neurde.api.core import Fields
from neurde.api.initialization import (
    InitialConditions,
    InitializeContext,
    box_fractions,
    cells_from_middle,
    initializer,
    paint_observables,
)
from neurde.api.physics import (
    ParametersHookContext,
    apply_freestream_closure,
    freestream_speed,
)
from neurde.api.solvers import KineticSolver
from pydantic import BaseModel, ConfigDict


def _klass_system_parameters(ctx: ParametersHookContext) -> BaseModel:
    """
    Close the freestream of a Klass benchmark with the stencil sound speed.

    The reference speed uses the stencil sound speed ``1 / sqrt(3)`` and not the
    thermodynamic one. The Klass benchmarks are defined against it. The hook logs a
    warning that the cases run on the D2Q9 ``F`` and ``G`` populations and not on the
    single population of the paper.

    Args:
        ctx: The hook context. It gives the parameters and the log.

    Returns:
        The parameters with the closure holding the viscosity, and the reference velocity
        set to ``mach / sqrt(3)``, the Mach number times the stencil sound speed.
    """
    if ctx.logger is not None:
        ctx.logger.warning(
            "lodi/* Klass benchmarks run on neurde dual-pop D2Q9 F+G "
            "(adapted T0≈0.2), not the paper's single-pop D2Q17/37 thermal "
            "LBM — NRBC geometry is comparable, discrete NSF / quantitative "
            "tables are not. See docs/notes/decisions/thermal_multispeed_lbm.md."
        )
    closed = apply_freestream_closure(ctx.parameters, hold="viscosity")
    mach = float(closed.mach or 0.0)
    reference = closed.reference.model_copy(update={"velocity": mach / math.sqrt(3.0)})
    return closed.model_copy(update={"reference": reference})


class ThermalStepIC(InitialConditions):
    """A tanh temperature step from ``temperature`` up to ``T1`` and back."""

    density: float
    """The uniform density."""
    temperature: float
    """The temperature ``T0`` at the two ends of the box."""
    T1: float | None = None
    """
    The plateau temperature.

    The value is ``1.0005 temperature`` when unset.
    """
    step_steepness: float = 0.5
    """
    The steepness of the tanh edges, in 1 / cell: ``tanh(steepness (cell - nx / 4))``.
    """


@initializer("thermal_step", initial_conditions=ThermalStepIC)
def init_thermal_step(
    solver: KineticSolver, ctx: InitializeContext, ic: ThermalStepIC
) -> Fields:
    """
    Paint a tanh temperature step in a uniform Mach stream, periodic along y.

    The temperature is ``temperature`` at the two ends of the box and ``T1`` in the
    middle. The tanh edges sit at a quarter and at three quarters of the box along x.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give the grid and ``N_simulations``.
        ic: The density, the temperatures and the steepness of the step.

    Returns:
        The fields of the initial state.
    """
    T0 = ic.temperature
    T1 = T0 * 1.0005 if ic.T1 is None else ic.T1
    steepness = ic.step_steepness
    u0 = float(freestream_speed(solver.physics))
    (nx, _) = solver.context.grid.counts

    def observables(
        x: torch.Tensor, y: torch.Tensor
    ) -> dict[str, torch.Tensor | float]:
        fraction, _ = box_fractions(solver, x, y)
        cells = fraction * nx  # across the box, in cells
        left = T1 + 0.5 * (T1 - T0) * (torch.tanh(steepness * (cells - nx / 4.0)) - 1.0)
        right = T1 - 0.5 * (T1 - T0) * (
            torch.tanh(steepness * (cells - 3.0 * nx / 4.0)) - 1.0
        )
        return {
            "density": ic.density,
            "temperature": torch.where(cells <= nx / 2.0, left, right),
            "velocity": torch.stack(
                [torch.full_like(cells, u0), torch.zeros_like(cells)], dim=-1
            ),
        }

    return paint_observables(solver, ctx, observables)


init_thermal_step.parameters(_klass_system_parameters)


class VortexShape(BaseModel):
    """The vortex in the coordinates of the paper, where the box is ``[-1, 1]^2``."""

    model_config = ConfigDict(extra="forbid")

    radius: float = 0.7
    """The radius inside which the vortex acts, in the coordinates of the paper."""
    b: float = 3.0 / 20.0
    """The width of the envelope ``2^(-r^2 / b^2)``, in the coordinates of the paper."""
    x0_hat: float = -0.5
    """The x position of the centre, in the coordinates of the paper."""
    y0_hat: float = 0.0
    """The y position of the centre, in the coordinates of the paper."""


class VortexIC(InitialConditions):
    """A thermal vortex in the freestream."""

    density: float
    """The uniform density."""
    temperature: float
    """The bulk temperature ``T0``."""
    vortex: VortexShape = VortexShape()
    """The shape of the vortex."""


@initializer("vortex", initial_conditions=VortexIC)
def init_vortex(solver: KineticSolver, ctx: InitializeContext, ic: VortexIC) -> Fields:
    """
    Paint a thermal vortex in the freestream.

    The state follows [@Klass2024, Sec. 4.2].

    Inside the radius, the velocity and the temperature carry a vortex of amplitude
    ``0.5 * 5 c_s Ma`` with the envelope ``2^(-r^2 / b^2)``. Outside it, the state is
    the uniform stream at the bulk temperature.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give the grid and ``N_simulations``.
        ic: The density, the temperature and the shape of the vortex.

    Returns:
        The fields of the initial state.
    """
    vortex = ic.vortex
    T0 = ic.temperature
    mach = float(solver.physics.physics_parameters.as_mapping().get("mach", 0.1))
    cs = 1.0 / math.sqrt(3.0)
    u0 = float(freestream_speed(solver.physics))
    amp = 0.5 * 5.0 * cs * mach

    def observables(
        x: torch.Tensor, y: torch.Tensor
    ) -> dict[str, torch.Tensor | float]:
        sx, sy = box_fractions(solver, x, y)
        hx, hy = 2.0 * sx - 1.0, 2.0 * sy - 1.0
        dx, dy = hx - vortex.x0_hat, hy - vortex.y0_hat
        r2 = dx * dx + dy * dy
        inside = r2 < vortex.radius * vortex.radius
        envelope = torch.pow(torch.tensor(2.0, dtype=hx.dtype), -r2 / (vortex.b**2))
        return {
            "density": ic.density,
            "temperature": torch.where(
                inside, T0 + hy * (amp * envelope), torch.full_like(hx, T0)
            ),
            "velocity": torch.stack(
                [
                    torch.where(
                        inside, u0 + amp * envelope * dy, torch.full_like(hx, u0)
                    ),
                    torch.where(inside, -amp * envelope * dx, torch.zeros_like(hx)),
                ],
                dim=-1,
            ),
        }

    return paint_observables(solver, ctx, observables)


init_vortex.parameters(_klass_system_parameters)


class AngularWaveShape(BaseModel):
    """
    The shape of the ridge.

    The amplitude defaults to ``0.1 temperature``, and the width ``sigma`` defaults to
    ``nx / 50``.
    """

    model_config = ConfigDict(extra="forbid")

    amplitude: float | None = None
    """
    The peak temperature rise.

    ``None`` means ``0.1 temperature``.
    """
    sigma: float | None = None
    """
    The standard deviation of the Gaussian, in cells.

    ``None`` means ``nx / 50``.
    """
    angle_deg: float = 0.0
    """The angle of the normal of the ridge to the x axis, in degrees."""


class AngularWaveIC(InitialConditions):
    """An oblique Gaussian temperature ridge in a quiet fluid."""

    density: float
    """The uniform density."""
    temperature: float
    """The bulk temperature ``T0`` away from the ridge."""
    angular_wave: AngularWaveShape = AngularWaveShape()
    """The shape of the ridge."""


@initializer("angular_wave", initial_conditions=AngularWaveIC)
def init_angular_wave(
    solver: KineticSolver, ctx: InitializeContext, ic: AngularWaveIC
) -> Fields:
    """
    Paint an oblique Gaussian temperature ridge.

    The state follows [@Klass2024, Sec. 4.3].

    The fluid is at rest. The ridge is a Gaussian in the distance from the middle of the
    box along the direction at ``angle_deg`` to the x axis.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give the grid and ``N_simulations``.
        ic: The density, the temperature and the ridge.

    Returns:
        The fields of the initial state.
    """
    wave = ic.angular_wave
    T0 = ic.temperature
    (nx, _) = solver.context.grid.counts
    amp = 0.1 * T0 if wave.amplitude is None else wave.amplitude
    sigma = nx / 50.0 if wave.sigma is None else wave.sigma
    phi = math.radians(wave.angle_deg)
    cphi, sphi = math.cos(phi), math.sin(phi)

    def observables(
        x: torch.Tensor, y: torch.Tensor
    ) -> dict[str, torch.Tensor | float]:
        from_x, from_y = cells_from_middle(solver, x, y)
        xi = cphi * from_x + sphi * from_y
        return {
            "density": ic.density,
            "temperature": T0 + amp * torch.exp(-(xi * xi) / (2.0 * sigma * sigma)),
            "velocity": 0.0,
        }

    return paint_observables(solver, ctx, observables)


init_angular_wave.parameters(_klass_system_parameters)
