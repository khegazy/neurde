# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the shallow-water physics, `ShallowWater`.

The registered ``shallow_water`` physics has a height population F whose first moment is
the momentum density. It has population models for the LBM and for the finite-volume solver.

Each physics keeps its class in its own `physics.py`. The module
`neurde.physics_schemes.plugins` imports it so that ``@register_physics`` runs.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, ClassVar, Final, override

import torch
from torch import Tensor

from neurde.calculators.stencil import LatticeStencil
from neurde.fields import Fields
from neurde.fields.variables.spec import VariableSpec, mesoscopic, observable
from neurde.physics_schemes.base.moment_source import MomentSource
from neurde.physics_schemes.base.physics import Gradient
from neurde.physics_schemes.base.pressure import PressureConvention
from neurde.physics_schemes.common.capabilities import (
    ConstantTemperature,
    GasConstant,
    StencilReader,
)
from neurde.physics_schemes.common.viscous import ViscousPhysics
from neurde.physics_schemes.registry import register_physics
from neurde.physics_schemes.shallow_water.parameters import (
    ShallowWaterPhysicsParameters,
)
from neurde.physics_schemes.shallow_water.shifted import (
    OPEN_FACE_GHOST_DEGREE,
    max_stable_celerity,
    max_stable_speed,
    product_form,
    reference_bulk_viscosity_ratio,
    reference_pressure_over_height,
)
from neurde.units.dimension import ACCELERATION, INVERSE_TIME, LENGTH, UnitDimension
from neurde.units.relaxation import floor_viscous_time, time_scale_of
from neurde.units.validation import CheckResult
from neurde.utils.differences import TAN_HALF_SYMBOL, derivative_weights

if TYPE_CHECKING:
    from neurde.grid import SpatialGrid
    from neurde.lattice import Lattice
    from neurde.units.validation import ScaleReport


@register_physics("shallow_water")
class ShallowWater(
    ViscousPhysics[ShallowWaterPhysicsParameters],
    ConstantTemperature,
    GasConstant,
    StencilReader,
):
    """
    The depth-averaged shallow-water physics.

    The population F is a height and not a density. Its zeroth moment is the height, and its
    first moment is the momentum density ``h u``. The registered name is ``shallow_water``.

    Args:
        physics_config: The physics config of the case.
        lattice: The lattice the physics binds. It has one or two horizontal axes.
        context: The run's context.
        logger: The process log of the run.
    """

    PhysicsParameters: Final = ShallowWaterPhysicsParameters

    pressure_convention: ClassVar[PressureConvention] = PressureConvention.NONE

    # height = Sum_q F_q. F is a LENGTH here, not a density — the divergence
    # that makes this pairing physics-owned rather than central.
    # The height is the mass of the population: ``momentum = Sum_q F_q c_q`` is ``h u``.
    stencil: LatticeStencil
    solid: Tensor | None
    phi_weights: tuple[float, ...]

    # -------------------------------------------------------------------------------- #
    #                                   DECLARATIONS                                   #
    # -------------------------------------------------------------------------------- #

    @classmethod
    @override
    def variables(cls, D: int) -> tuple[VariableSpec, ...]:
        """
        Return the shallow-water population and its observables.

        The depth replaces the density.

        Args:
            D: The number of spatial dimensions.

        Returns:
            The variable specs of the physics.
        """
        owner = cls.__name__
        return (
            observable("height", D, owner=owner, dimension=LENGTH),
            observable("velocity", D, owner=owner, vector=True),
            observable("temperature", D, owner=owner),
            observable("bed_height", D, owner=owner, record=False, dimension=LENGTH),
            mesoscopic("time_scale", owner=owner),
        )

    @classmethod
    @override
    def unit_dimensions(cls, D: int) -> dict[str, UnitDimension | None]:
        """
        Return the unit dimensions of the parameters of the physics.

        All are independent of ``D``. Gravity is an acceleration and the Coriolis
        parameter is a rate. The height and the bed under it are lengths, which their
        variables state.

        Args:
            D: The number of spatial dimensions.

        Returns:
            The unit dimension of each quantity.
        """
        return {
            **super().unit_dimensions(D),
            "gravity": ACCELERATION,
            "coriolis": INVERSE_TIME,
        }

    # -------------------------------------------------------------------------------- #
    #                                     BINDING                                      #
    # -------------------------------------------------------------------------------- #

    @override
    @torch.compiler.disable
    def setup_system_parameters(self, lattice: Lattice) -> None:
        """
        Bind the lattice and a periodic stencil.

        The solver binds its stencil (:meth:`bind_stencil`). The grid is refreshed at every
        rollout, so the method does not rebuild the stencil there.

        Args:
            lattice: The lattice to bind.

        Raises:
            ValueError: If the lattice has more than two axes.
        """
        if lattice.D > 2:
            raise ValueError(
                "shallow_water is depth-averaged, with one or two horizontal axes; "
                f"{lattice.name} has {lattice.D}"
            )
        super().setup_system_parameters(lattice)
        self.stencil = LatticeStencil(
            self.context.layout, lattice, frozenset(range(lattice.D))
        )
        self.solid = None
        self.phi_weights = derivative_weights(5, TAN_HALF_SYMBOL)

    @override
    def update_spatial_variables(self, grid: SpatialGrid) -> None:
        if bool(torch.any(self.lattice.shifts != 0)):
            raise NotImplementedError(
                "shallow_water: the shifted-equilibrium model is derived for the "
                "unshifted D2Q9; a lattice shift is not supported."
            )
        super().update_spatial_variables(grid)
        if self.physics_parameters.coriolis is not None and self.lattice.D != 2:
            raise ValueError(
                "shallow_water: the rotation of the plane is a force between the two "
                f"horizontal velocity components; {self.lattice.name} has {self.lattice.D}"
            )

    # -------------------------------------------------------------------------------- #
    #                       STATE: CLOSURE AND EQUATION OF STATE                       #
    # -------------------------------------------------------------------------------- #

    @override
    def get_observables(self, moments: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """
        Return the observables of the moments.

        The height is the primary field, a length recorded under ``height``. The velocity is
        ``momentum / height``.

        Args:
            moments: The height and the momentum density.

        Returns:
            The height, the velocity and the temperature.
        """
        height = moments["height"]
        return {
            "height": height,
            "velocity": moments["momentum_density"] / self.numeric.clamp_floor(height),
            "temperature": self.constant_temperature(height),
        }

    def height_moment(self, variables: Mapping[str, Tensor], order: int) -> Tensor:
        """
        Return the moment of the population of a shallow layer: ``h`` or ``h u``.

        Args:
            variables: The observables, with ``height`` and, for order 1, ``velocity``.
            order: The order of the moment, 0 or 1.

        Returns:
            The height, shape ``(B, 1, *spatial)``, or the momentum, with the components
            of the velocity.

        Raises:
            ValueError: If the order is not 0 or 1.
        """
        match order:
            case 0:
                return variables["height"]
            case 1:
                return variables["height"] * variables["velocity"]
            case _:
                raise ValueError(f"height_moment has no order {order}")

    # -------------------------------------------------------------------------------- #
    #                                    RELAXATION                                    #
    # -------------------------------------------------------------------------------- #

    @override
    def relaxation_temperature(self, observables: Mapping[str, Tensor]) -> Tensor:
        """
        Return ``P0 / h``, the pressure per unit depth that the viscosity is taken over.

        The value is ``theta_0`` for ``lattice``, or ``g h / 2`` of each cell for ``hydrostatic``.

        Args:
            observables: The observables of the state. The method reads ``height``.

        Returns:
            The temperature ``P0 / h``.
        """
        if self.physics_parameters.pressure_split == "lattice":
            return super().relaxation_temperature(observables)
        return self.reference_pressure_ratio(
            self.numeric.clamp_floor(observables["height"])
        )

    @override
    def startup_observables(self) -> dict[str, Tensor]:
        """
        Return the state of the largest reference depth for ``hydrostatic``.

        ``hydrostatic`` relaxes fastest at the largest depth, where its time is ``nu / (g h / 2)``.
        The ``lattice`` split has no state to say.

        Returns:
            The height of the state for ``hydrostatic``, and an empty mapping for ``lattice``.
        """
        if self.physics_parameters.pressure_split == "lattice":
            return {}
        return {"height": self.solver_parameters.reference.height.amax()}

    # -------------------------------------------------------------------------------- #
    #                                     SOURCES                                      #
    # -------------------------------------------------------------------------------- #

    @override
    def moment_source(self, fields: Fields, moments: dict[str, Tensor]) -> MomentSource:
        """
        Return the force on the momentum, ``h u = sum f c + F(u) / 2``.

        The ``force`` is the part of ``F`` that does not depend on the velocity. The pressure that
        the equilibrium leaves out and the bed belong to it. The rotation does depend on the
        velocity. It is the acceleration response ``K = f [[0, 1], [-1, 0]]`` (``-f z x u``). The
        velocity that is read off is the one at which the half step is taken, and the half step
        solves for it. This is the trapezoid rule of a rotation, which does not change the speed of
        the flow. The explicit rule makes it grow by ``(f dt)^2 / 2`` a step.

        Args:
            fields: The fields of the run.
            moments: The moments of the populations. The method reads ``height``.

        Returns:
            The summed source.
        """
        self.solid = fields.obstacles.get("solid_mask")
        height = self.numeric.clamp_floor(moments["height"])
        return MomentSource(
            force=self.pressure_remainder_force(height)
        ) + self.physical_source(
            {**fields.observables, "height": height},
            lambda field: self.stencil.gradient(field, self.solid),
        )

    @override
    def physical_source(
        self, observables: Mapping[str, Tensor], gradient: Gradient
    ) -> MomentSource:
        """
        Return the force of the bed and the rotation.

        The rotation is an acceleration response. It follows the velocity and does no work.

        Args:
            observables: The observables of the state.
            gradient: The gradient operator. It differentiates the bed.

        Returns:
            The source. It is empty where the plane is flat and still.
        """
        return MomentSource(
            force=self.bed_force(observables, gradient),
            response=self.physics_parameters.coriolis_response(self.lattice.D),
        )

    # -------------------------------------------------------------------------------- #
    #                                   CAPABILITIES                                   #
    # -------------------------------------------------------------------------------- #

    @override
    def constant_temperature(self, like: Tensor) -> Tensor:
        """Isothermal temperature, one per sample, broadcasting over ``like``'s axes."""
        return self.physics_parameters.temperature * self.numeric.ones(
            (like.shape[0], *[1] * (like.ndim - 1))
        )

    @property
    @override
    def gas_constant(self) -> Tensor:
        """
        ``R = 1``.

        The ``R T`` of the frame is the pressure per unit depth, ``g h / 2``.
        """
        return self.physics_parameters.R_specific

    @override
    def bind_stencil(self, stencil: LatticeStencil) -> None:
        self.stencil = stencil

    # -------------------------------------------------------------------------------- #
    #                                    SPECIFICS                                     #
    # -------------------------------------------------------------------------------- #

    def axis_derivatives(self, vector: Tensor) -> Tensor:
        """
        Return ``∂_a v_a`` for each axis ``a``, with no sum.

        The correction ``Phi`` takes the derivatives in this form. The difference has five
        points and the symbol ``2 tan(k / 2)``. Past an open face it
        reads a ghost of degree :data:`~neurde.physics_schemes.shallow_water.shifted.OPEN_FACE_GHOST_DEGREE`.
        At a wall it reads the mirror image.

        Args:
            vector: The vector field, shape ``(B, D, *s)``.

        Returns:
            The derivatives, shape ``(B, D, *s)``.
        """
        return self.stencil.diagonal_derivative(
            vector,
            weights=self.phi_weights,
            degree=OPEN_FACE_GHOST_DEGREE,
            solid=self.solid,
        )

    def get_hydrostatic_pressure(self, height: Tensor) -> Tensor:
        """
        Return ``g h^2 / 2``, the pressure of the water column.

        This is the equation of state of the physics. Each solver realizes it as it likes. The
        finite-volume step holds all of it in the temperature of the frame. The LBM in Case A holds
        only ``theta_0 h`` of it.

        Args:
            height: The depth ``h``.

        Returns:
            The pressure.
        """
        return 0.5 * self.physics_parameters.gravity * height**2

    def bed_force(
        self, observables: Mapping[str, Tensor], gradient: Gradient
    ) -> Tensor | None:
        """
        Return ``-g h grad(z_b)``, the force of the bed on the water over it.

        Args:
            observables: The observables of the state. The method reads ``height`` and ``bed_height``.
            gradient: The gradient operator. It differentiates the bed.

        Returns:
            The force, or ``None`` on a flat bottom, where the state has no ``bed_height``.
        """
        bed = observables.get("bed_height")
        if bed is None:
            return None
        return -self.physics_parameters.gravity * observables["height"] * gradient(bed)

    def reference_pressure_ratio(self, height: Tensor) -> Tensor:
        """
        Return ``P0 / h``, which is ``theta_0`` (Case A) or ``g h / 2`` (Case B).

        The values are [@Hosseini2025, Eqs. 28 and 29].

        Args:
            height: The depth ``h``.

        Returns:
            ``P0 / h``, shaped like ``height``.
        """
        parameters = self.physics_parameters
        return reference_pressure_over_height(
            parameters.pressure_split,
            height,
            parameters.gravity,
            self.lattice.reference_temperature,
        )

    def pressure_remainder_force(self, height: Tensor) -> Tensor:
        """
        Return the force ``-grad(P - P0)`` that the equilibrium leaves out.

        The reference pressure of the equilibrium does not carry it.

        The formula is [@Hosseini2025, Eq. 25]. The force is zero for Case B, whose equilibrium
        carries all of the pressure.

        Args:
            height: The depth ``h``.

        Returns:
            The force, shape ``(B, D, *s)``.
        """
        if self.physics_parameters.pressure_split != "lattice":
            return height.new_zeros(height.shape[0], self.lattice.D, *height.shape[2:])
        theta0 = self.lattice.reference_temperature
        return -self.stencil.gradient(
            self.get_hydrostatic_pressure(height) - theta0 * height, self.solid
        )

    def shifted_source(
        self, observables: Mapping[str, Tensor], force: Tensor
    ) -> Tensor:
        """
        Return ``f* - f_eq`` at the current observables for *force*.

        The model applies the force itself.

        The force includes the pressure that the equilibrium leaves out, the bed, the
        rotation of the plane and whatever else the model applies. See
        [@Hosseini2025, Eqs. 22-27], with ``lambda = dt``.

        The numeric ``f_eq`` stands on both sides. A learned equilibrium in the BGK relaxation then
        does not enter the correction, and the difference is exactly zero when ``F`` and ``Phi`` are.
        ``Phi`` is the Galilean correction of [@Hosseini2025, Eq. 26]. The case can state a bulk viscosity other than that of the reference pressure. Then ``Phi`` also holds the second term of that equation, ``-P0 (eta / nu - kappa) ∇·u``.

        Args:
            observables: The observables of the state. The method reads ``height`` and ``velocity``.
            force: The force that the model applies, shape ``(B, D, *s)``.

        Returns:
            The source population, shape ``(B, Q, *s)``.
        """
        parameters = self.physics_parameters
        height = self.numeric.clamp_floor(observables["height"])
        velocity = observables["velocity"]
        theta0 = self.lattice.reference_temperature
        links = self.lattice.grad_abscissae
        theta = self.reference_pressure_ratio(height)
        phi = -self.axis_derivatives(
            height * velocity * (velocity**2 + 3.0 * (theta - theta0))
        )
        if parameters.bulk_viscosity_ratio is not None:
            excess = parameters.bulk_viscosity_ratio - reference_bulk_viscosity_ratio(
                parameters.pressure_split, self.lattice.D
            )
            divergence = self.axis_derivatives(velocity).sum(dim=1, keepdim=True)
            phi = phi - height * theta * excess * divergence
        xi = velocity + force / height
        shifted = product_form(height, xi, theta + xi**2 + phi / height, links)
        return shifted - product_form(height, velocity, theta + velocity**2, links)

    # -------------------------------------------------------------------------------- #
    #                                CHECKS AND REPORTS                                #
    # -------------------------------------------------------------------------------- #

    @override
    def solver_unit_numbers(self) -> dict[str, float]:
        """
        Return the unit numbers of the setup.

        The collision time of Case B depends on the depth, which the state says. So the setup holds
        only the reference temperature of the lattice for Case B.

        Returns:
            The unit numbers of the parent for the ``lattice`` split, and only
            ``reference_temperature`` otherwise.
        """
        if self.physics_parameters.pressure_split != "lattice":
            return {"reference_temperature": self.lattice.reference_temperature}
        return super().solver_unit_numbers()

    @override
    def validation_checks(self, plan: ScaleReport) -> list[CheckResult]:
        """
        Check the celerity and the reference velocity against the stability limits.

        The checks compare both values with what the pressure split is linearly stable at, for this
        time scale
        (:func:`~neurde.physics_schemes.shallow_water.shifted.max_stable_celerity`,
        :func:`~neurde.physics_schemes.shallow_water.shifted.max_stable_speed`). A
        failure is a warning only.

        The viscous time of ``hydrostatic`` is taken at the largest depth, where it is smallest.
        Every number is that of the solver, whichever units the context is in.

        Args:
            plan: The scale report of the run.

        Returns:
            The checks of the parent, followed by the celerity row and, when a reference velocity
            exists, the velocity row.
        """
        checks = super().validation_checks(plan)
        parameters = self.solver_parameters
        split = parameters.pressure_split
        celerity = float(torch.as_tensor(parameters.celerity).amax())
        times = self.viscous_times(self.startup_observables(), **self.lattice_step())
        floored = floor_viscous_time(
            times[self.populations.mass_label], self.numeric.eps
        )
        # The limit rises with tau, so the smallest viscous time is the conservative one.
        tau = float(time_scale_of(floored).amin())
        speed = parameters.velocity_init
        reference = 0.0 if speed is None else float(torch.as_tensor(speed).amax())
        max_celerity = max_stable_celerity(split, tau, reference)
        max_speed = max_stable_speed(split, celerity, tau)

        checks.append(
            CheckResult(
                "wave celerity limit",
                "WARN" if celerity >= max_celerity else "PASS",
                celerity,
                f"(< {max_celerity:.4g} cells/step)",
                f"sqrt(gh) = {celerity:.4g}: the {split} split at tau = {tau:.4g} and "
                f"the reference velocity {reference:.4g} is stable below {max_celerity:.4g}",
                remediation=(
                    "reduce 'gravity' or 'mean_height', raise the viscosity, or "
                    "increase the grid resolution"
                ),
            )
        )
        if speed is not None:
            checks.append(
                CheckResult(
                    "reference velocity limit",
                    "WARN" if reference > max_speed else "PASS",
                    reference,
                    f"(<= {max_speed:.4g} cells/step)",
                    f"velocity_init = {reference:.4g}: compressibility errors or a "
                    f"'supersonic' instability are likely above {max_speed:.4g}",
                    remediation="reduce the reference velocity (the Froude number)",
                )
            )
        return checks
