# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the ``compressible_mhd`` physics config: reference scales and parameters.

Each physics has its own file so that it registers its config in ``PHYSICS_CONFIGS`` and
:mod:`neurde.physics_schemes.compressible_mhd` reads its parameters without the other
physics.

The block is what a case states for compressible ideal MHD, validated.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Literal, Self, override

from pydantic import ConfigDict, Field, model_validator

from neurde.config.physics.base import (
    PHYSICS_CONFIGS,
    BaseParameters,
    BaseReferenceSpec,
    PhysicsBlockConfig,
)

if TYPE_CHECKING:
    pass


class CompressibleMhdReferenceSpec(BaseReferenceSpec):
    """The length and the speed that the Reynolds numbers are taken with."""

    length: float | None = Field(default=None, gt=0.0)
    """The length ``L``, the longest side of the domain when unset."""

    velocity: float | None = Field(default=None, gt=0.0)
    """
    The speed ``U``: the rms speed of the initial state.

    The initializer of the case states it, through its ``parameters`` hook, when the
    case authors a Reynolds number. State it here for a case whose initializer does not.
    """


class CompressibleMhdParameters(BaseParameters):
    """The case parameters of compressible ideal MHD (Hydra and compose)."""

    model_config = ConfigDict(extra="forbid")

    out_of_plane: ClassVar[bool] = True
    """
    True: ``dimension: 3`` on a two-dimensional grid gives ``u_z`` and ``B_z`` (2.5-D).

    The LBM step carries them. The finite-volume step and the learned parts do not.
    """

    specific_heat_ratio: float = Field(gt=1.0)
    """The ratio of specific heats ``gamma`` of the gas, ``p = (gamma - 1) e``."""

    relaxation_excess: float | None = Field(default=None, gt=0.0)
    """
    The excess ``tau - 1/2`` of the relaxation time, as a fraction of the step.

    The excess is over the half step. The finite-volume solver relaxes by
    ``tau = relaxation_excess dt``, which is the collision that the lattice makes. The
    diffusion of the physics is then numerical. It is ``(tau - 1/2) c_s^2`` on the
    second moment of every population. It is a stabiliser and not a viscosity. Its value
    in physical units follows from the step and so from the grid.

    The paper's solar-wind run relaxes BGK at a lattice time of 0.51, an excess of 0.01
    [@Bukreev2026, Table 2]. The shipped cases use 0.0034.
    The value cannot be lowered faster than the grid is refined, or the run diverges.
    State exactly one of this, ``reynolds`` and ``kinematic_viscosity``.
    """

    reynolds: float | None = Field(default=None, gt=0.0)
    """
    The Reynolds number ``Re = U L / nu``, with ``U`` and ``L`` of ``reference``.

    It states the viscosity ``nu`` of the gas as a number of the flow. It sets the
    diffusion of the momentum populations, ``nu = (tau - 1/2) c_s^2`` (see
    :attr:`relaxation_excess`), whatever the grid and the step.
    """

    kinematic_viscosity: float | None = Field(default=None, gt=0.0)
    """The viscosity ``nu``, in the case's units."""

    prandtl_m: float | None = Field(default=None, gt=0.0)
    """
    The magnetic Prandtl number ``Pm = nu / eta``.

    With a Reynolds number or a viscosity, state exactly one of this,
    ``magnetic_reynolds`` and ``magnetic_resistivity``.
    """

    magnetic_reynolds: float | None = Field(default=None, gt=0.0)
    """The magnetic Reynolds number ``Rm = U L / eta``, which equals ``Pm Re``."""

    magnetic_resistivity: float | None = Field(default=None, gt=0.0)
    """The resistivity ``eta``, in the case's units."""

    reference: CompressibleMhdReferenceSpec | None = None
    """
    The length and the speed of the Reynolds numbers.

    A numerical dissipation has none. The initializer of the case states the speed, and
    the longest side is the length.
    """

    # The dissipation is numerical (``relaxation_excess``, with a share of its own for the
    # field) or physical (a Reynolds number or a viscosity, a magnetic number or a
    # resistivity). The model states each once.
    @model_validator(mode="after")
    def _dissipation_one_of(self) -> Self:
        """Require one gas dissipation input and a matching field input."""
        gas = {
            name: getattr(self, name)
            for name in ("relaxation_excess", "reynolds", "kinematic_viscosity")
        }
        if sum(value is not None for value in gas.values()) != 1:
            raise ValueError(
                "compressible_mhd parameters: set exactly one of "
                "relaxation_excess, reynolds and kinematic_viscosity."
            )
        field = {
            name: getattr(self, name)
            for name in ("prandtl_m", "magnetic_reynolds", "magnetic_resistivity")
        }
        stated = [name for name, value in field.items() if value is not None]
        if self.relaxation_excess is not None:
            if stated:
                raise ValueError(
                    f"compressible_mhd parameters: {stated} state a physical "
                    "resistivity, and relaxation_excess a numerical dissipation; "
                    "magnetic_relaxation_excess is the field's share of the latter."
                )
        else:
            if len(stated) != 1:
                raise ValueError(
                    "compressible_mhd parameters: a physical viscosity takes exactly "
                    "one of prandtl_m, magnetic_reynolds and magnetic_resistivity."
                )
            if self.magnetic_relaxation_excess is not None:
                raise ValueError(
                    "compressible_mhd parameters: magnetic_relaxation_excess is the "
                    "field's share of relaxation_excess; with a viscosity state the "
                    "resistivity."
                )
        return self

    @classmethod
    @override
    def validate_compose_closed(cls, parameters: BaseParameters) -> BaseParameters:
        """
        Re-check the block, and require the speed that a Reynolds number needs.

        The initializer of the case states the speed once the compose is closed.

        Args:
            parameters: The parameters block after compose closure.

        Returns:
            The validated parameters.

        Raises:
            ValueError: If ``reynolds`` or ``magnetic_reynolds`` is set and
                ``reference.velocity`` is not.
        """
        closed = super().validate_compose_closed(parameters)
        assert isinstance(closed, CompressibleMhdParameters)
        needs_speed = (
            closed.reynolds is not None or closed.magnetic_reynolds is not None
        )
        if needs_speed and (
            closed.reference is None or closed.reference.velocity is None
        ):
            raise ValueError(
                "compressible_mhd parameters: reynolds and magnetic_reynolds are taken "
                "with the rms speed of the initial state, which this case's initializer "
                "does not state: author physics.parameters.reference.velocity."
            )
        return closed

    magnetic_relaxation_excess: float | None = Field(default=None, gt=0.0)
    """
    The excess ``tau - 1/2`` of the magnetic-field populations.

    It is to those populations as ``relaxation_excess`` is to the others. On the
    finite-volume solver it covers the cleaning scalar too. When unset, it is
    ``relaxation_excess``.

    Each population carries a variable and its flux. Its excess over a half step is the
    diffusion of that variable, ``(tau - 1/2) c_s^2``. On the finite-volume solver the
    excess is a fraction of the step, and it is ``tau / dt``. This excess is the
    diffusion of the magnetic field, apart from the gas's. It is a numerical
    resistivity, the Dellar cleaning of the divergence. The best value is not the gas's
    and not the same on both solvers (docs/kinetic-theory/compressible-mhd.qmd, "Relaxation
    times").
    """

    internal_energy_share: float = Field(default=1e-3, ge=0.0)
    """
    The share of the total energy that a realizable cell keeps as internal energy.

    This is the limiter of the finite-volume solver. The pressure
    ``(gamma - 1) (E - rho |u|^2 / 2 - |B|^2 / 2)`` is a small difference of large
    energies in a cold, fast or strongly magnetized region. It can come out negative. A
    cell that has less than this share of ``E`` left is out of the set in which the
    realizability limiter holds the step. The flux through its faces is blended toward
    the Rusanov flux until the cell has the share. The lattice solver does not read it.
    """

    cleaning_speed: float = Field(default=0.75, ge=0.0, lt=1.0)
    """
    The speed ``c_h`` of the divergence-cleaning waves, as a share of ``sqrt(theta)``.

    ``sqrt(theta)`` is the reference speed of the lattice. This field applies to the
    finite-volume solver, whose populations include the scalar ``psi`` of the
    generalized Lagrange multiplier formulation ([@Dedner2002]). ``0`` switches the
    cleaning off, and with it the Powell source, which only the lattice solver applies.

    The face-flux transport of D2Q16 runs to 0.9 and stops at 0.95. The waves of the
    ``psi``-``B`` system must stay inside the second moment of the node set. The lattice
    D2Q9 takes 0.25 of ``sqrt(theta) = 0.58`` and not 0.3. 0.75 leaves a margin on the
    D2Q16 sets that this physics steps on. The lattice solver has no such population and
    does not read this field.
    """

    cleaning_damping: float = Field(default=1.0, gt=0.0)
    """
    The damping constant ``C_r`` of the cleaning waves.

    ``psi`` decays at ``c_h / (C_r L)``, with ``L`` the longest side of the domain.
    ``C_r`` is a ratio of two times. The damping takes the first. A wave takes the
    second to cross the domain ([@Tomida2026]). The ``c_p^2 / c_h`` of [@Dedner2002]
    has a dimension. Between 0.05 and 1 the divergence of the Orszag-Tang vortex did
    not depend on ``C_r``.
    """


@PHYSICS_CONFIGS.register
class CompressibleMhdPhysicsConfig(PhysicsBlockConfig):
    """The ``physics:`` block of the ``compressible_mhd`` physics."""

    # The tag that selects this physics in the `physics:` union.
    type: Literal["compressible_mhd"] = "compressible_mhd"
    # The authored parameters. A run needs them, because completing the parameters
    # refuses `None`.
    parameters: CompressibleMhdParameters | None = None
