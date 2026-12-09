# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define WallConditionConfig, the wall policy of an obstacle.

The policy holds the enforcement type and the momentum, thermal, magnetic, geometry and
reconstruction choices. A validator checks each key against the types that read it.

``WallManager``, ``neurde.obstacles``, ``neurde.ibm`` and ``runtime.control.dd`` read it.
It is separate from the continuum IBM spec in ``obstacles.py``, because ``neurde.ibm``
needs the wall policy without that spec and a merge would couple them.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class WallConditionConfig(BaseModel):
    """
    What an obstacle's wall does: the one wall vocabulary ``WallManager`` reads.

    ``type`` picks the enforcement: ``solid_wall`` links, a ``link_bounce_back`` thin
    wall or a ``fixed_equilibrium`` volume. The other keys apply to the types that read
    them.

    ``solid_wall`` reads ``geometry``, ``reconstruction``, ``momentum``, ``thermal``,
    ``interior``, ``apply_ladd_correction`` and the thermal values. ``momentum`` is
    ``stationary_noslip`` (bounce-back) or ``free_slip`` (specular reflection, no
    shear). ``interpolation_degree`` is the degree, 1 to 3, of the ``bouzidi``
    geometry's interpolation along the link.

    ``fixed_equilibrium`` reads ``density``, ``temperature`` and ``velocity``. So does a
    ``solid_wall`` interior that is held at equilibrium.

    ``thermal`` is the wall policy of the energy population. A physics with no energy
    population has none to set. A written ``thermal`` is refused there, and ``none`` is
    the one value it can take. Left unwritten, ``thermal`` is the policy of the physics:
    ``isothermal`` where the run has an energy population and ``none`` where it has not.

    ``magnetic`` is the wall that a magnetic population sees. ``conducting`` has no
    normal gradient. ``insulating`` holds the field ``wall_field``, zero when not given.
    A run that carries a magnetic population has to say which, and no other run does.
    """

    model_config = ConfigDict(extra="forbid")

    # The enforcement of the wall. The loader sets ``fixed_equilibrium`` for a
    # ``FixedEquilibriumRegion`` and defaults a ``RigidWall`` to ``link_bounce_back``.
    type: Literal["solid_wall", "link_bounce_back", "fixed_equilibrium"] = "solid_wall"
    # The momentum condition of a ``solid_wall``. ``free_slip`` is a halfway specular
    # reflection and takes no Bouzidi, Grad or Ladd option.
    momentum: Literal["stationary_noslip", "free_slip"] = "stationary_noslip"
    # The wall policy of the energy population. ``None`` takes ``isothermal`` where the
    # run has one and ``none`` where it has not.
    thermal: Literal["none", "isothermal", "adiabatic", "robin"] | None = None
    # The placement of the links. ``bouzidi`` interpolates along the link to a curved
    # wall, with ``interpolation_degree``.
    geometry: Literal["halfway", "bouzidi"] = "halfway"
    # The degree of the ``bouzidi`` interpolation along the link. A value above 1 needs
    # ``geometry: bouzidi``.
    interpolation_degree: Annotated[int, Field(ge=1, le=3)] = 1
    # The rule that sets the populations at the wall. ``halfway`` is the link wall of
    # both solvers. ``grad`` is the Grad ghost cell of the finite-volume solver, which
    # holds a wall temperature. The LBM refuses it.
    reconstruction: Literal["halfway", "grad"] = "halfway"
    # What the cells inside a ``solid_wall`` do. ``fixed_equilibrium`` resets them after
    # the link condition has read the outgoing populations.
    interior: Literal["active", "fixed_equilibrium"] = "active"
    # The temperature of an isothermal ``grad`` wall, in the case's units. It also gives
    # the temperature of the ``fixed_equilibrium`` interior of a ``solid_wall`` and the
    # ``T_eq`` of a ``robin`` wall, when those are unset. An isothermal halfway link
    # wall does not read it, and the LBM refuses it there unless the interior holds it.
    wall_temperature: float | None = None
    # The temperature of a ``fixed_equilibrium`` volume, in the case's units. ``None``
    # takes the initial condition, then the reference temperature of the physics.
    temperature: float | None = None
    # The mass observable of a ``fixed_equilibrium`` volume: the density, or the depth
    # for shallow water, in the case's units. ``None`` takes the initial condition, then
    # the physics parameter.
    density: float | None = None
    # The velocity of a ``fixed_equilibrium`` volume, in the case's units. A number
    # fills every component. A list has one entry or one for each axis. ``None`` means
    # 0.
    velocity: float | list[float] | None = None
    # The wall of a magnetic population. A run with one has to state it, and a run
    # without one refuses it.
    magnetic: Literal["conducting", "insulating"] | None = None
    # The field at an insulating magnetic wall.
    wall_field: list[float] | None = None
    # The flux ``F`` of temperature into the fluid, ``-D dT/dn = F``, of an
    # ``adiabatic`` wall, in the case's units: a temperature times a speed. ``None`` and
    # 0 give zero normal flux.
    wall_flux: float | None = None
    # The speed ``k_r`` of a ``robin`` thermal wall: ``F = k_r (T_eq - T)``, in the
    # case's units of length per time. ``robin`` requires it.
    reaction_rate: float | None = None
    # The temperature ``T_eq`` that a ``robin`` wall relaxes toward, in the case's
    # units. ``None`` takes ``wall_temperature``, then the initial temperature.
    equilibrium_temperature: float | None = None
    # Adds Ladd's moving-wall correction after the bounce-back. A ``grad`` wall refuses
    # it, and so does the finite-volume solver. A wall that moves in the LBM needs it.
    apply_ladd_correction: bool = False

    @model_validator(mode="after")
    def _require_policy_values(self) -> WallConditionConfig:
        """Require the values that a wall policy needs."""
        if (
            self.type == "solid_wall"
            and self.thermal == "robin"
            and self.reaction_rate is None
        ):
            raise ValueError(
                "robin wall requires reaction_rate (Li F = k_r (T_eq - T))"
            )
        if self.interpolation_degree > 1 and self.geometry != "bouzidi":
            raise ValueError(
                "interpolation_degree is the degree of the Bouzidi interpolation "
                "(geometry: bouzidi)"
            )
        if self.momentum == "free_slip" and (
            self.geometry != "halfway"
            or self.reconstruction != "halfway"
            or self.apply_ladd_correction
        ):
            raise ValueError(
                "momentum: free_slip is a halfway specular reflection: it takes "
                "geometry: halfway, reconstruction: halfway and no Ladd correction"
            )
        if self.apply_ladd_correction and self.reconstruction == "grad":
            raise ValueError(
                "apply_ladd_correction corrects the bounce-back of a halfway "
                "reconstruction, and a grad wall builds its own ghost cells instead: "
                "set reconstruction: halfway, or drop apply_ladd_correction"
            )
        if self.wall_field is not None and self.magnetic != "insulating":
            raise ValueError("wall_field is the field at an insulating wall")
        if self.reconstruction == "grad":
            if self.geometry != "halfway":
                raise ValueError(
                    "a Grad wall is a staircase: its ghost cells are reflected about "
                    f"the face between cells, so geometry: {self.geometry} is not "
                    "supported"
                )
            if self.thermal == "robin":
                raise ValueError(
                    "a Grad wall is isothermal or adiabatic: a Robin flux is a "
                    "halfway wall's"
                )
            if self.magnetic is not None:
                raise ValueError(
                    "a Grad wall has no ghost cells for a magnetic population: "
                    "wall.magnetic needs reconstruction: halfway"
                )
        if self.magnetic is not None and self.geometry != "halfway":
            raise ValueError(
                "a magnetic wall is bounced back over halfway links; wall.geometry: "
                f"{self.geometry} is not supported"
            )
        return self
