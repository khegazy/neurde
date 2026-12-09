# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the viscous times of a physics whose viscosity states how its populations relax.

The module defines `ViscousPhysics`, the base of the acoustic, shallow water, weakly
compressible and MHD physics. It holds the viscous time, the Reynolds length and the
check that the viscosity asks for a time above the floor of the collision.

The class sits between `BasePhysics` and the isothermal physics. A physics of this kind
inherits it. A merge into the base would give these methods to every physics, also to
those without a viscosity that states a time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, override

from torch import Tensor

from neurde.physics_schemes.base.physics import BasePhysics
from neurde.physics_schemes.base.physics_parameters import ViscousPhysicsParameters
from neurde.units.validation import CheckResult

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.config.components.physics import PhysicsConfig
    from neurde.context.context import NeurdeContext
    from neurde.fields import Fields
    from neurde.lattice.lattice import Lattice
    from neurde.logging import NeurdeProcessLog
    from neurde.units.validation import ScaleReport


class ViscousPhysics[ViscousParametersT: ViscousPhysicsParameters](
    BasePhysics[ViscousParametersT]
):
    """
    A physics whose populations relax by the time a viscosity states.

    The viscous time of the mass population is ``nu_l / theta`` ([@Krueger2017, Eq. 4.17]).
    ``nu_l`` comes from the physics parameters. ``theta`` is the lattice reference temperature,
    or the pressure per unit density of the cell where that varies
    (:meth:`relaxation_temperature`). The collision time is ``tau = 1/2 +`` that time at the
    lattice step, and ``t + dt / 2`` at a finite-volume step
    (:meth:`~neurde.physics_schemes.base.physics.BasePhysics.viscous_times`).

    The physics computes the time at each collision from the parameters in the units of the
    solver and never keeps it. A driven viscosity reaches the next step with nothing to
    refresh, and a built solver holds no time. The time is stated as asked. The collision
    keeps it at its validity bound where it reads it
    (:func:`~neurde.units.relaxation.floor_viscous_time`). This mixin reports when the
    viscosity asked for is below that bound.

    A physics whose populations do not dissipate alike overrides ``viscous_times``, as MHD
    does for the resistivity of the magnetic field. It gets the same check row for each
    population.

    A physics of this kind inherits from this class, parametrized by its own physics-parameters
    type. The constructor logs the length on which the Reynolds number is measured, when the
    case has a Reynolds number.

    Args:
        physics_config: The physics config of the case.
        lattice: The lattice the physics binds.
        context: The run's context.
        logger: The process log that receives the Reynolds-length message.
    """

    def __init__(
        self,
        physics_config: PhysicsConfig,
        lattice: Lattice,
        context: NeurdeContext,
        *,
        logger: NeurdeProcessLog,
    ) -> None:
        super().__init__(physics_config, lattice, context, logger=logger)
        parameters = context.physics_parameters.case
        reynolds = parameters.tensor_by_name("reynolds")
        if reynolds is not None:
            stated = parameters.reference.length is not None
            length = float(self.reynolds_length) * context.units.conversion.C_x
            logger.info(
                f"the Reynolds number {float(reynolds):.6g} is measured on "
                f"{'reference.length' if stated else 'the first length of the domain'}, "
                f"{length:.6g}"
            )

    @property
    def reynolds_length(self) -> Tensor:
        """
        The length a Reynolds number is measured on, in the units of the solver.

        The length is ``reference.length`` when the case states one. Otherwise it is the
        first length of the domain. It is a length and not a count of cells. A level of
        a refined grid, a patch or a rank measures the same fluid as the whole domain
        only when they share this length.
        """
        stated = self.context.physics_parameters.case.reference.length
        length = (
            self.numeric.tensor(self.context.grid.case.lengths[0])
            if stated is None
            else stated
        )
        return length / self.context.units.conversion.C_x

    @property
    @override
    def kinematic_viscosity_lattice(self) -> Tensor:
        """
        The lattice viscosity ``nu_l`` of the parameters, in the units of the solver.

        Its Reynolds number is measured on :attr:`reynolds_length`, whichever units the
        context is in.
        """
        return self.solver_parameters.resolve_kinematic_viscosity(self.reynolds_length)

    def relaxation_viscosity(self) -> Tensor:
        """
        Return the kinematic viscosity that the viscous time is taken over.

        The value is per cell or uniform. A physics whose viscosity varies by node states it here.

        Returns:
            The viscosity, in the units of the solver.
        """
        return self.kinematic_viscosity_lattice

    def relaxation_temperature(self, observables: Mapping[str, Tensor]) -> Tensor:
        """
        Return the ``theta`` that the viscous time of the mass population is taken over.

        The viscous time is ``t = nu / theta``. The default ``theta`` is the reference temperature
        of the lattice. Where the pressure per unit density varies from cell to cell, a physics
        states ``theta`` in each cell from *observables*.

        Args:
            observables: The observables of the state. The default does not read them.

        Returns:
            The temperature ``theta``, a scalar or a field.
        """
        del observables
        return self.numeric.tensor(self.lattice.reference_temperature)

    def startup_observables(self) -> dict[str, Tensor]:
        """
        Return the state at which the startup report states the viscous times.

        A physics whose :meth:`relaxation_temperature` reads a state returns the state at which the
        viscous time is smallest. That state is the conservative one for a floor. The default is
        none.

        Returns:
            The observables of that state, by name.
        """
        return {}

    def viscous_time_checks(
        self, observables: Mapping[str, Tensor], step: Mapping[str, Tensor]
    ) -> list[CheckResult]:
        """
        Return one WARN row per population whose viscosity asks for too small a time.

        The rows cover each constant-time population.

        The row is named ``viscous time``. The floor is ``eps dt``, and the collision keeps the
        time at the floor.

        Args:
            observables: The observables at which the times are stated.
            step: The lattice step, with the keys of :meth:`lattice_step`. Its ``dt`` sets the
                floor.

        Returns:
            The WARN rows, empty when every time is at or above the floor.
        """
        floor = self.numeric.eps * float(step["dt"])
        mass = self.populations.mass_label
        rows = []
        for label, time in self.viscous_times(observables, **step).items():
            asked = float(time.amin())
            if asked >= floor:
                continue
            rows.append(
                CheckResult(
                    "viscous time" if label == mass else f"viscous time ({label})",
                    "WARN",
                    asked,
                    f"(>= {floor:.3g})",
                    f"the viscosity of {label} asks for a viscous time of {asked:.4g}, "
                    "below the floor the collision keeps it at",
                    remediation="raise the viscosity (lower the Reynolds number) or refine the grid",
                )
            )
        return rows

    @override
    def validation_checks(self, plan: ScaleReport) -> list[CheckResult]:
        """
        Add the viscous-time checks of the lattice to the checks of the parent.

        The lattice states its floor at startup, because its step is one unit of time. The floor of
        the finite-volume step depends on the step. :meth:`rollout_checks` reports it.

        Args:
            plan: The scale report of the run.

        Returns:
            The checks of the parent followed by the viscous-time rows.
        """
        checks = super().validation_checks(plan)
        return [
            *checks,
            *self.viscous_time_checks(self.startup_observables(), self.lattice_step()),
        ]

    @override
    def rollout_checks(self, fields: Fields) -> list[CheckResult]:
        """
        Add the viscous-time checks of a finite-volume step to the checks of the parent.

        The checks compare the viscous times of the state with the floor of the own ``dt`` of the
        step. The lattice reported its floor at startup.

        Args:
            fields: The fields of the run.

        Returns:
            The checks of the parent, followed on a finite-volume step by the viscous-time rows.
        """
        checks = super().rollout_checks(fields)
        if self.solver_family == "lbm":
            return checks
        step = {**self.lattice_step(), "dt": fields.observables["dt"]}
        return [*checks, *self.viscous_time_checks(fields.observables, step)]

    @override
    def solver_unit_numbers(self) -> dict[str, float]:
        """
        Add the viscous numbers of the lattice step to the unit numbers of the parent.

        The numbers are the lattice viscosity ``nu_l`` that the parameters ask for and
        the viscosity ``nu_relax_l`` that the relaxation takes its time over. They also
        include the collision time ``tau1`` of the physics. The method gives
        ``nu_relax_l`` and ``tau1`` as the minimum over the cells of the grid. It adds
        nothing at a finite-volume step, because the collision time of that step depends
        on its ``dt``.

        Returns:
            The unit numbers of the parent. For an LBM step they include ``reference_temperature``,
            ``nu_l``, ``nu_relax_l``, ``tau1`` and, with a stated Reynolds number, ``L_l``.
        """
        numbers = super().solver_unit_numbers()
        if self.solver_family != "lbm":
            return numbers
        numbers = {
            **numbers,
            "reference_temperature": self.lattice.reference_temperature,
            "nu_l": self.kinematic_viscosity_lattice.amin().item(),
            "nu_relax_l": self.relaxation_viscosity().amin().item(),
            "tau1": self.get_collision_time_scale().amin().item(),
        }
        if self.physics_parameters.similarity().reynolds is not None:
            numbers["L_l"] = self.reynolds_length.item()
        return numbers

    @override
    def viscous_time(
        self,
        observables: Mapping[str, Tensor],
        *,
        dt: Tensor,
        node_variance: Tensor,
    ) -> Tensor:
        """
        Return the viscous time of the mass population, ``nu / theta``.

        Args:
            observables: The observables of the state, read by :meth:`relaxation_temperature`.
            dt: The time step. The method does not read it.
            node_variance: The variance of the lattice nodes. The method does not read it.

        Returns:
            The viscous time.
        """
        del dt, node_variance
        return self.relaxation_viscosity() / self.relaxation_temperature(observables)
