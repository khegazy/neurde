# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the ``solver:`` block: its three configs and the SOLVER_CONFIGS registry.

``solver.type`` picks the member: :class:`LBMSolverConfig`, :class:`FiniteVolumeSolverConfig`,
:class:`SurrogateSolverConfig` or a config that a plugin registers in ``SOLVER_CONFIGS``.
Each member holds the settings of its own solver and refuses those of another, so a finite-volume
case without a CFL number, an LBM case with one and a surrogate case without a network
all fail at validation, with the field named.

The file is separate because :mod:`neurde.solver`, the LBM stream operators, the finite-volume
solver and the public API (:mod:`neurde.public`) import it. The transport and diagnostics
classes that the finite-volume member composes sit in ``finite_volume_policy_models``.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    SerializeAsAny,
    model_validator,
)

from neurde.config.finite_volume_policy_models import (
    DugksTransportConfig,
    SemiLagrangianTransportConfig,
    StageSchemeConfig,
    TransportConfig,
)
from neurde.config.variants import Variants

from .surrogate import SurrogateModelConfig


class InterpolationKernelConfig(BaseModel):
    """
    The kernel that reconstructs a population at a fractional offset.

    The kernel reads the neighbours of the population. The code is in
    ``neurde/solver/lbm/stream/interpolation.py``. ``degree`` is the polynomial degree: 1
    is linear and 3 is cubic. The error of one shift falls as ``h**(degree + 1)``, so
    the numerical dissipation and dispersion of a wave that takes many steps fall with
    it.

    ``bspline`` interpolates with a cardinal B-spline of degree 3 or 5. Its errors are
    smaller than those of the Lagrange kernel of the same degree. The cost is a long
    filter of about 40 or 60 taps per axis.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # ``lagrange`` or ``bspline``. A ``bspline`` kernel has smaller errors than the
    # Lagrange kernel of its degree, at the cost of a longer filter.
    family: Literal["lagrange", "bspline"] = "lagrange"
    # The polynomial degree: 1 is linear and 3 is cubic. A ``bspline`` kernel takes 3 or
    # 5.
    degree: int = Field(default=1, ge=1, le=5)

    @model_validator(mode="after")
    def _validate_spline_degree(self) -> InterpolationKernelConfig:
        if self.family == "bspline" and self.degree not in (3, 5):
            raise ValueError(f"a bspline kernel has degree 3 or 5, got {self.degree}")
        return self


class SolverConfigBase(BaseModel):
    """
    The settings that every solver type shares.

    The block selects the numerical solver that drives the physical ``physics``. The
    physical system itself (``compressible_fluids``, ``acoustic`` and others) is
    configured separately under ``physics`` (see
    ``neurde/config/components/physics.py``). Each member of :data:`SOLVER_CONFIGS` adds
    the settings of its own solver, and ``extra="forbid"`` refuses those of the others.
    The block is frozen, so that a member can narrow ``type`` to its own tag.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: str
    """Which solver: the tag of the class that reads the block."""


SOLVER_CONFIGS = Variants("solver", SolverConfigBase)
"""The solvers of ``case.solver`` by ``type``: a solver registers its own."""


@SOLVER_CONFIGS.register
class LBMSolverConfig(SolverConfigBase):
    """
    The settings of the lattice Boltzmann solver.

    They set its streaming operator and how it stores its populations. The solver is
    :class:`~neurde.solver.lbm.solver.LBMSolver`. ``configs/solver/lbm.yaml`` is the
    preset.
    """

    # The tag that selects this config in ``SOLVER_CONFIGS``.
    type: Literal["lbm"] = "lbm"
    # LBM pull-stream gather. Matches configs/solver/lbm.yaml.
    gather: Literal["vectorized", "sequential"] = "sequential"
    # How a fractional ``lattice.shifts`` or a fractional link scale (an acoustic
    # medium) is interpolated. Linear is the first-order scheme of the shifted-lattice
    # literature. A medium wants degree 3 or more.
    interpolation: InterpolationKernelConfig = Field(
        default_factory=InterpolationKernelConfig
    )
    # Low precision option: store the mass population as its departure from rest,
    # ``f - w`` [@Skordos1993; @Lehmann2022]. The populations then sit near 0, where
    # floating point is finest. A weakly compressible flow at a low Mach number resolves
    # its density fluctuation in single precision. The flow is the same to roundoff, in
    # any precision, and the files record the full populations. The option needs a physics
    # that supports it, the polynomial equilibrium and a collision that does not take the
    # logarithm of a population. It is unset and not false, so that a run that does not
    # ask keeps the identity key it had.
    shifted_populations: Literal[True] | None = None


@SOLVER_CONFIGS.register
class FiniteVolumeSolverConfig(SolverConfigBase):
    """
    The settings of the finite-volume solver.

    The solver is :class:`~neurde.solver.finite_volume.solver.FiniteVolumeSolver`. ``transport`` chooses
    how the populations move between cells: the DUGKS face flux, which is the default,
    or the semi-Lagrangian flux read (``docs/finite-volume/solver.qmd``). The
    ``solver/finite_volume_*`` presets set it. ``cfl`` has no default, because the right value
    depends on the transport. The fluid ``specific_heat_ratio``, ``viscosity`` and
    ``prandtl`` live on ``physics.physics``.
    """

    # The tag that selects this config in ``SOLVER_CONFIGS``.
    type: Literal["finite_volume"] = "finite_volume"
    # The base CFL number, the fraction of a cell that the fastest signal crosses in a
    # step. A refusal halves it and each accepted step raises it by 1.05, back to this
    # value.
    cfl: float
    # The CFL number below which a refusal ends the run (``solver_stopped:cfl_min``).
    # ``None`` is the machine epsilon of the dtype of the run: 2.2e-16 in float64 and
    # 1.2e-7 in float32. Below it a step moves information by less than roundoff
    # relative to the cell. Every refusal halves the CFL number, so consecutive refusals
    # reach it after ``ceil(log2(cfl / eps))`` of them. That is 50 for ``cfl = 0.2`` in
    # float64 and 21 in float32.
    cfl_min: float | None = None
    # An absolute floor on a refused step, in the time unit of the solver (the lattice
    # time that its ``dt`` is taken in). Below it the run stops
    # (``solver_stopped:min_dt``). ``None`` is the floor of the clock. A step must
    # advance the clock, which in floating point fails when ``dt < eps t``. So the run
    # stops on a refused step below ``eps max(t, dt_0)``, whatever the units. ``dt_0``
    # is the first step proposed. It stands in for ``t`` while the clock is at zero.
    min_dt: float | None = None
    # A step on a CFL number under this fraction of ``cfl`` counts toward
    # ``stall_steps``. ``None`` takes ``STALL_CFL_RATIO``, ``1e-3``, in
    # ``AbortControls.for_dtype``. This is patience, not roundoff. The CFL
    # number creeps up by a factor of 1.05 per accepted step and halves per refusal. So
    # it can recover only while fewer than ``ln 1.05 / (ln 1.05 + ln 2) = 6.6 %`` of
    # the trials are refused.
    stall_cfl_ratio: float | None = None
    # The number of accepted steps in a row under ``stall_cfl_ratio`` that ends the run
    # (``solver_stopped:cfl_stalled``). ``None`` takes ``STALL_STEPS``, 1000, in
    # ``AbortControls.for_dtype``. That is about seven times
    # the ``ln(1e3) / ln(1.05) = 142`` accepted steps that the CFL number needs to creep
    # from ``1e-3`` of its base back to its base.
    stall_steps: int | None = None
    # How the populations move between cells: ``dugks`` for the face flux or
    # ``semi_lagrangian`` for the flux read. The ``solver/finite_volume_*`` presets set it.
    transport: TransportConfig = Field(default_factory=DugksTransportConfig)
    # How the step pairs the collision with the transport. `None` is the trapezoid scheme of
    # [@Kallikounis2022]. A stage scheme solves for the stages of a Runge-Kutta tableau and
    # is stable at a CFL number above 1 (`StageSchemeConfig`).
    time_scheme: StageSchemeConfig | None = None
    # Whether the solver counts and captures the stabilizer telemetry: the face
    # predictor-corrector counters, the failure snapshot and the reject log.
    stabilizer_telemetry: bool = False
    # The density below which a region is a vacuum, in units of the reference density of
    # the run (the unit density of the solver). A cell and every neighbour of it (the
    # ``3^D`` box) below it relax in at most one crossing time of the cell
    # (:data:`~neurde.constants.VACUUM_RELAXATION_CROSSINGS`) instead of ``mu / p``,
    # which is unbounded where the pressure vanishes. The gas there is collisionless,
    # the closure cannot hold it, and its cells heat and cut the step. The relaxation
    # conserves mass, momentum and energy. ``None`` leaves ``tau = mu / p`` everywhere.
    # The value is a tolerance: ``1e-4`` leaves the density and pressure outside the
    # vacuum as they were and takes a double rarefaction from 10519 steps to 1145.
    vacuum_density: float | None = Field(default=None, gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def _the_k3_limiter_is_for_a_sweep_of_one_cell(self) -> FiniteVolumeSolverConfig:
        """
        Refuse a CFL number above 1 for the K3 limiter of the semi-Lagrangian step.

        The limiter is derived for a sweep of at most one cell a step.

        Returns:
            The config.

        Raises:
            ValueError: If the transport is semi-Lagrangian with the ``k3_tvd`` limiter
                and ``cfl`` is above 1.
        """
        if (
            isinstance(self.transport, SemiLagrangianTransportConfig)
            and self.transport.limiter == "k3_tvd"
            and self.cfl > 1.0
        ):
            raise ValueError(
                "the K3 limiter of the semi-Lagrangian transport is derived for a sweep of "
                f"at most one cell a step: solver.cfl is {self.cfl}"
            )
        return self


@SOLVER_CONFIGS.register
class SurrogateSolverConfig(SolverConfigBase):
    """
    The settings of a learned surrogate that replaces the solver.

    ``model`` is the architecture (FNO and others). See the ``surrogate`` config group.
    """

    # The tag that selects this config in ``SOLVER_CONFIGS``.
    type: Literal["surrogate"] = "surrogate"
    # The network architecture, selected by ``model.type``. Compose folds the
    # ``surrogate`` preset into it.
    model: SurrogateModelConfig


SolverConfig = Annotated[
    SerializeAsAny[SolverConfigBase],
    BeforeValidator(SOLVER_CONFIGS.validate),
]
"""The ``solver`` block: the solver that its ``type`` selects among
:data:`SOLVER_CONFIGS`, which ``lbm``, ``finite_volume`` and ``surrogate`` fill and a plugin adds
to."""
