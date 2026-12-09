# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the transport and diagnostics policy of a finite-volume solver.

The policy sets how the populations move between cells and what the solver reports.
``transport`` is a tagged union on ``type``: the DUGKS face-flux scheme
(:class:`DugksTransportConfig`: MUSCL reconstruction and the face predictor-corrector)
or the semi-Lagrangian flux read (:class:`SemiLagrangianTransportConfig`). Each carries
its own knobs, with their defaults, so a knob of the other transport is refused and not
ignored. The ``configs/solver/finite_volume_*.yaml`` presets are the single source of truth for
the values.

The transport and solver code in ``neurde.solver.finite_volume`` imports these classes without the
run-level :class:`~neurde.config.components.solver.FiniteVolumeSolverConfig`, which imports this
file.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PcSeed = Literal["average", "roe", "muscl"]
FacePredictorTemperatureAverage = Literal["linear", "sqrt"]
FluxLimiterName = Literal["none", "k3_tvd"]


class DugksReconstructionConfig(BaseModel):
    """
    The reconstruction of the face states.

    ``muscl`` turns it on. ``scheme`` names the reconstruction of the populations
    (:data:`neurde.solver.finite_volume.reconstruction.schemes.RECONSTRUCTIONS`). The schemes are:

    - ``mp<K>``, such as ``mp5`` (the default) or ``mp7``: the polynomial through an odd
      ``K >= 5`` cells, with its face values under the MP constraint. It reads
      ``K // 2`` cells beyond each side of the face along every axis.
    - ``teno<K>``, such as ``teno5`` or ``teno6``: TENO of any order ``K >= 5``, the
      polynomial of the candidate stencils that are smooth. It reads ``K // 2`` cells as
      well.
    - ``teno5thinc``, ``teno6thinc`` and ``teno8thinc``: TENO with a tanh step in the
      cells whose density or pressure holds a discontinuity.
    - A limiter's piecewise-linear profile as in [@Kallikounis2022], such as ``van_leer`` or
      ``minmod``.

    A scheme or a limiter that a project registers is a name too. The solver checks the
    name when it is built, against what is registered then.

    ``limiter`` names the slope limiter (:data:`neurde.utils.limiters.LIMITER_CLASSES`)
    of what has no scheme of its own: the seed of the face state and the staged sources.
    """

    model_config = ConfigDict(extra="forbid")

    # Whether the face states are reconstructed. It also picks the default seed of the
    # face predictor.
    muscl: bool = True
    # The slope limiter, by name in `LIMITER_CLASSES`, for what has no scheme of its
    # own: the seed of the face state and the staged sources.
    limiter: str = "van_leer"
    # The reconstruction of the populations, by name, such as `mp5`, `teno6` or
    # `van_leer`. The class docstring lists the schemes.
    scheme: str = "mp5"


class DugksFacePCConfig(BaseModel):
    """
    The face predictor-corrector: its seed and its temperature average.

    ``seed`` is ``None`` for the MUSCL seed when the reconstruction is on and for the
    average otherwise (:attr:`DugksTransportConfig.seed`).
    """

    model_config = ConfigDict(extra="forbid")

    # The seed of the face predictor. `None` takes `muscl` when the reconstruction is
    # on, and `average` otherwise.
    seed: PcSeed | None = None
    # How the face predictor averages the temperature of two cells. `linear` averages
    # `T`, and `sqrt` averages `sqrt(T)` and squares the mean.
    temperature_average: FacePredictorTemperatureAverage = "sqrt"


class DugksTransportConfig(BaseModel):
    """
    The DUGKS face-flux transport.

    References:
        - [@Kallikounis2022]
    """

    model_config = ConfigDict(extra="forbid")

    # The tag that selects this transport in the `transport` union.
    type: Literal["dugks"] = "dugks"
    # The reconstruction of the face states and its slope limiter.
    reconstruction: DugksReconstructionConfig = Field(
        default_factory=DugksReconstructionConfig
    )
    # The seed and the temperature average of the face predictor-corrector.
    face_pc: DugksFacePCConfig = Field(default_factory=DugksFacePCConfig)

    @property
    def seed(self) -> PcSeed:
        """The face predictor's seed: the stated one, else MUSCL if it reconstructs."""
        if self.face_pc.seed is not None:
            return self.face_pc.seed
        return "muscl" if self.reconstruction.muscl else "average"


class SemiLagrangianTransportConfig(BaseModel):
    """
    The semi-Lagrangian transport of the finite-volume solver.

    Through each face, the nodes that move toward it carry the integral of the K3
    reconstruction over the interval that they sweep in the step. The reconstruction is
    the one of [@Reyhanian2023].
    The flux read is in :mod:`neurde.solver.finite_volume.transport.flux_read`.

    The two cells of a face share one flux, so the cells conserve what they hold to
    roundoff with no repair. A periodic box and a box closed by slip walls keep each
    conserved quantity of the box to roundoff. The flux of each face goes through the
    realizability limiter of the physics where it has one. What lies past a face of the
    domain or a wall is the ghost cells of :mod:`neurde.solver.finite_volume.transport.ghosts`.

    A face that is open lets what the flow carries cross it, and the run does not track
    that. The ghost cell of an open face is the edge cell, so a wave that reaches the
    face changes the mass of the box by the mass that flows out through it. A Sod tube
    on 16 open cells changes its mass by the flow through its two end faces to four
    digits, and not before a wave reaches them. The same tube on a periodic box or
    between slip walls keeps its mass to roundoff. A fixed-state face gives or takes
    what it holds in the same way. The probe measured the mass alone. Momentum and
    energy cross a face by the same flux.

    A node sweeps ``c dt / dx`` cells in a step, and ``solver.cfl`` is the most that a node
    sweeps (:class:`~neurde.config.components.solver.FiniteVolumeSolverConfig`). The
    ``solver.cfl`` can exceed 1. A node that sweeps more than one cell carries the cells that
    it crosses whole, and the part of the last one that it reaches. The other cases keep a
    step of at most one cell: a wall, a refined patch, the K3 limiter and a tanh step. A
    realizability limiter falls back to Rusanov steps that each keep the cells in the set
    where one step does not.

    ``reconstruction`` is the profile of a cell that the flux integrates
    (:data:`neurde.solver.finite_volume.reconstruction.schemes.RECONSTRUCTIONS`):

    - ``mp<K>``: an odd ``K >= 5``, with ``mp5`` the default.
    - ``teno<K>``: TENO of any order ``K >= 5``. ``teno6thinc`` and the like add a tanh
      step at a discontinuity.
    - ``parabolic3``: the parabola through three cells of the K3 kernel [@Reyhanian2023].
    - A limited slope, such as ``van_leer``, ``minmod`` or ``mc``.

    ``limiter`` ``k3_tvd`` multiplies the corrections of the reconstruction by the
    limiter of [@Reyhanian2023, Eq. 52]. That limiter is a function of the slopes of
    the zeroth moment of each population. It keeps a shock from ringing.

    The limiter follows the density alone. So a flow of uniform density, such as a shear
    wave, is read at first order where the density differs by noise. The decay of a
    shear wave is 1.8 times the viscous rate with the limiter and 1.01 without it.
    """

    model_config = ConfigDict(extra="forbid")

    # The tag that selects this transport in the `transport` union.
    type: Literal["semi_lagrangian"] = "semi_lagrangian"
    # The profile of a cell that the flux integrates, by name: `mp<K>`, `teno<K>`,
    # `parabolic3` or a limited slope.
    reconstruction: str = "mp5"
    # The flux limiter. `k3_tvd` limits the corrections of the reconstruction and needs
    # `parabolic3`. `none` applies no limiter.
    limiter: FluxLimiterName = "none"

    @model_validator(mode="after")
    def _limiter_is_the_k3_one(self) -> SemiLagrangianTransportConfig:
        """Refuse a limiter on a reconstruction other than ``parabolic3``."""
        if self.limiter != "none" and self.reconstruction != "parabolic3":
            raise ValueError(
                f"limiter {self.limiter!r} is made for the parabola through three cells "
                f"('parabolic3'), not {self.reconstruction!r}"
            )
        return self


class StageSchemeConfig(BaseModel):
    """
    A time scheme that solves for the stages of a Runge-Kutta tableau.

    The scheme integrates the collision along the characteristic. Each stage of the tableau
    shifts the populations by a part of the step and relaxes them, and the stages couple
    through one nonlinear solve (a Newton step whose linear system is solved by GMRES). The
    step is far more stable than the trapezoid step at a CFL number above 1, because the
    trapezoid step amplifies the non-equilibrium modes that the shift rotates. A stage solve
    that fails, or a stage that the nodes cannot represent, refuses the trial, and the CFL
    number halves as for any refusal. The scheme conserves mass, momentum and energy to
    roundoff on a periodic box.

    It is made for the semi-Lagrangian transport of a compressible gas, with no forcing, no
    walls and one batch. The heat flux relaxes at its own time when the Prandtl number is not
    1. The solver refuses another run when it is built or when the first step starts.

    A trial that the plain stage solve cannot finish has no root in the states that the gas can
    take, for instance at a density jump of two orders of magnitude where a stage of a tableau
    with a negative entry holds a negative energy. With ``limit_stages`` the scheme solves such
    a trial again with each stage but the last written as one flux that the realizability
    limiter of the physics limits once per axis. The residual of that system is not smooth
    where the limiter acts, so the second solve may not converge either, and the trial is then
    refused as before.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # The implicit tableau, by name (`neurde.utils.ode.TABLEAUX`): `lobatto_iiic_2` or
    # `radau_iia_2`.
    tableau: str
    # The largest residual of the stage equations, relative to one, that ends the Newton
    # iteration.
    newton_tol: float = Field(default=1e-9, gt=0.0)
    # The residual above which the solve counts as failed. A solve that stalls under it is
    # accepted.
    accept_tol: float = Field(default=1e-6, gt=0.0)
    # The most Newton iterations of a step.
    max_newton: int = Field(default=30, ge=1)
    # The bound on the moments of `eq(F) - F` of a stage. Above it the nodes cannot represent
    # the equilibrium of the stage, and the trial is refused.
    moment_tol: float = Field(default=1e-9, gt=0.0)
    # Whether a trial that the plain stage solve cannot finish is solved again with every stage
    # but the last written as one limited flux. The second solve conserves, and a trial that the
    # plain solve finishes is the same with or without it.
    limit_stages: bool = True

    @model_validator(mode="after")
    def _the_accept_tolerance_holds_the_newton_tolerance(self) -> StageSchemeConfig:
        """Refuse an accepted residual below the one that the iteration aims at."""
        if self.accept_tol < self.newton_tol:
            raise ValueError(
                f"accept_tol {self.accept_tol} is below newton_tol {self.newton_tol}"
            )
        return self


TransportConfig = Annotated[
    DugksTransportConfig | SemiLagrangianTransportConfig,
    Field(discriminator="type"),
]


for _m in (
    DugksReconstructionConfig,
    DugksFacePCConfig,
    DugksTransportConfig,
    SemiLagrangianTransportConfig,
    StageSchemeConfig,
):
    _m.model_rebuild()

__all__ = [
    "DugksFacePCConfig",
    "DugksReconstructionConfig",
    "DugksTransportConfig",
    "FacePredictorTemperatureAverage",
    "FluxLimiterName",
    "PcSeed",
    "SemiLagrangianTransportConfig",
    "StageSchemeConfig",
    "TransportConfig",
]
