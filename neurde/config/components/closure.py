# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the numeric closure configs, the closed-form and solved equilibria.

:data:`~neurde.config.components.closure_base.ClosureConfig` selects among them and the
learned equilibrium (:class:`~neurde.config.components.learned_closure.LearnedClosure`)
by ``type``.

This file is separate from closure_base.py because each class in
:mod:`neurde.equilibrium_closures.numeric` imports its own config from here. The file
imports learned_closure so that the learned config registers too.
"""

from __future__ import annotations

from typing import Literal

from .closure_base import CLOSURE_CONFIGS, ClosureConfigBase
from .learned_closure import LearnedClosure  # noqa: F401


class MaxentClosure(ClosureConfigBase):
    """What the two Levermore closures share: the Newton solve for the multipliers."""

    # uint8 cell maps when store_cell_maps / record_cell_maps: keep <= 255.
    max_iterations: int = 50
    # The absolute tolerance on the infinity norm of the moment residual. The solve runs
    # per unit density.
    atol: float = 1e-12
    # The bound on the largest component of a Newton step. ``None`` sets no bound.
    delta_clip: float | None = 2.5
    # The number of trial step sizes ``1, 1/2, 1/4, ...`` that the Newton update tries.
    # 0 turns the line search off.
    line_search: int = 8
    # Where a cell that did not converge at the previous step starts its Newton solve.
    # ``zero`` starts from zero multipliers. ``analytic`` starts from the closed-form
    # multipliers of its mass and mean velocity.
    initial_guess: Literal["zero", "analytic"] = "zero"
    # The Tikhonov term added to the diagonal of the Jacobian. ``None`` takes the
    # machine epsilon of the dtype of the run.
    jacobian_reg: float | None = 1e-12
    # The bound on the absolute value of each multiplier.
    lambda_clamp: float = 1e6


@CLOSURE_CONFIGS.register
class LevermoreClosure(MaxentClosure):
    """The Levermore equilibrium closure."""

    # The closure tag. ``levermore`` selects this closure.
    type: Literal["levermore"] = "levermore"
    # The tolerance of the closure of a compressible flow. It is looser than the base
    # one, which the isothermal closure keeps.
    atol: float = 1e-6


@CLOSURE_CONFIGS.register
class LevermoreIsothermalClosure(MaxentClosure):
    """The isothermal MaxEnt (Levermore) equilibrium closure."""

    # The closure tag. ``levermore_isothermal`` selects this closure.
    type: Literal["levermore_isothermal"] = "levermore_isothermal"
    # The isothermal closure starts from the analytic multipliers by default, unlike the
    # base default.
    initial_guess: Literal["zero", "analytic"] = "analytic"


@CLOSURE_CONFIGS.register
class ExtendedClosure(ClosureConfigBase):
    """The extended (non-equilibrium) closure."""

    # The closure tag. ``extended`` selects this closure.
    type: Literal["extended"] = "extended"


@CLOSURE_CONFIGS.register
class PolynomialClosure(ClosureConfigBase):
    """The polynomial closure."""

    # The closure tag. ``polynomial`` selects this closure.
    type: Literal["polynomial"] = "polynomial"
    # ``swe`` selects the shallow-water equilibrium. ``fluid`` or ``None`` selects the
    # isothermal fluid.
    physics_type: str | None = None


@CLOSURE_CONFIGS.register
class GradClosure(ClosureConfigBase):
    """
    The Maxwellian of a cell's observables as the nodes of its population carry it.

    The closure serves the finite-volume DUGKS. ``quantity`` picks the population.
    ``mass`` takes ``rho`` of the mass population. ``energy`` takes
    ``(C_v - D/2) rho T`` of the population that carries the energy the translation
    leaves.

    The population is the Grad expansion of the Maxwellian on the lattice's nodes.
    """

    # The closure tag. ``grad`` selects this closure.
    type: Literal["grad"] = "grad"
    # Which population the closure fills. ``mass`` takes ``rho`` of the mass population.
    # ``energy`` takes ``(C_v - D/2) rho T`` of the energy population.
    role: Literal["mass", "energy"] = "mass"


@CLOSURE_CONFIGS.register
class EntropicClosure(ClosureConfigBase):
    """
    The entropic closure.

    It can also compute derived output populations.
    """

    # The closure tag. ``entropic`` selects this closure.
    type: Literal["entropic"] = "entropic"


@CLOSURE_CONFIGS.register
class MhdFClosure(ClosureConfigBase):
    """The numeric Dellar F equilibrium of ideal MHD."""

    # The closure tag. ``mhd_f`` selects this closure.
    type: Literal["mhd_f"] = "mhd_f"


@CLOSURE_CONFIGS.register
class MhdGClosure(ClosureConfigBase):
    """The numeric Dellar G equilibrium, with a vector-valued output."""

    # The closure tag. ``mhd_g`` selects this closure.
    type: Literal["mhd_g"] = "mhd_g"


@CLOSURE_CONFIGS.register
class LinearFluxClosure(ClosureConfigBase):
    """
    The linear flux equilibrium of one conserved variable of a vectorial physics.

    The population is ``w_i (Q + c_i . Phi / cs^2)``. ``type`` names which variable's
    flux the closure is built from. The ``_glm`` types are the energy and field fluxes
    of ideal MHD. They use the divergence-cleaning scalar of the generalized Lagrange
    multiplier formulation. The own variable of that scalar is ``flux_psi``.

    References:
        - [@Bukreev2026]
        - [@Dedner2002]: the generalized Lagrange multiplier formulation.
    """

    # The closure tag, which also picks the conserved variable whose flux the closure
    # builds.
    type: Literal[
        "flux_mass",
        "flux_momentum",
        "flux_energy",
        "flux_field",
        "flux_energy_glm",
        "flux_field_glm",
        "flux_psi",
    ]
