# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the typed domain boundary conditions of a case.

The authored block is face-first. ``Periodic`` names the periodic axes. Each other axis
(``x``, ``y`` or ``z``) gives a ``low`` and a ``high`` face, each of one ``type``::

    boundary_conditions:
      Periodic: { axes: [y] }
      x:
        low:  { type: inlet, absorbing: { width: 30, sigma_max: 0.3 } }
        high: { type: neuman, absorbing: { width: 30, sigma_max: 0.5 } }

The two solver families read the same block, so the schema is one file in the config
layer. The lattice-Boltzmann (LBM) family builds a boundary class from each face
(:meth:`DomainFace.lbm_kwargs`). The finite-volume (DUGKS and the finite-volume solver) family resolves each
face to a ghost-state spec (:mod:`neurde.solver.finite_volume.boundaries.resolution`). A type that
only one family implements says so in its ``families``. The other family refuses it by
name and does not ignore it.

Every face type is a model with the keys that the type takes, and a face is the union of
them, tagged on ``type``. A misspelt key, an unknown type or a missing required key is
an error that names the face when the case is composed.

A face is open to a plugin. Its model registers with :data:`FACE_CONFIGS` under its
``type``, an LBM face registers its boundary class under the same tag
(:func:`~neurde.solver.lbm.boundaries.registry.register_lbm_boundary`), and a finite-volume face
registers its behaviour under it
(:func:`~neurde.solver.finite_volume.boundaries.registry.register_finite_volume_face`). A face that a
``split`` or ``fixed_strip`` face may hold also extends :class:`NestableFace`.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Annotated, Any, ClassVar, Literal, Self

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    SerializeAsAny,
    model_validator,
)

from neurde.config.variants import Variants
from neurde.constants import PRESSURE_OUTLET_TAU_FLOOR
from neurde.utils.layout import SPATIAL_AXIS_NAMES

from ..plain import to_plain_value

BOUNDARY_CONDITIONS_ATTR = "boundary_conditions"

type AxisName = Literal["x", "y", "z"]
type Family = Literal["lbm", "finite_volume"]

type FaceSide = Literal["low", "high"]
"""
The side of an axis.

``low`` is the face at the minimum coordinate. ``high`` is the face at the maximum.
"""

FACE_SIDES: tuple[FaceSide, ...] = ("low", "high")


@dataclass(frozen=True, slots=True)
class FaceSpec:
    """
    One domain face.

    Args:
        axis: The normal direction: 0 for x, 1 for y, 2 for z.
        side: ``"low"`` for the face at the minimum coordinate, ``"high"`` for the face
            at the maximum.
    """

    axis: int
    side: FaceSide

    @property
    def boundary_index(self) -> int:
        """The LBM ``boundaries`` index of the face: 0 for low, 1 for high."""
        return 0 if self.side == "low" else 1


class FiniteVolumeBoundaryConditionError(ValueError):
    """Invalid or incomplete ``boundary_conditions`` for a finite-volume run."""


class _Spec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AbsorbingSponge(_Spec):
    """A sponge buffer nested on a face: ``width`` cells, peak damping ``sigma_max``."""

    # The buffer depth in cells, counted inward from the face.
    width: int = Field(gt=0)
    # The peak damping at the face: the fraction per step of the departure from rest
    # that the buffer removes. It falls to zero at ``width`` as a square.
    sigma_max: float


class BoundaryFace(_Spec):
    """
    What every face states beside its type.

    A face model registers with :data:`FACE_CONFIGS` under its ``type``. A face that the
    LBM family implements also registers its boundary class under the same tag
    (:func:`~neurde.solver.lbm.boundaries.registry.register_lbm_boundary`). A face that
    the finite-volume family implements registers its behaviour
    (:func:`~neurde.solver.finite_volume.boundaries.registry.register_finite_volume_face`).
    """

    # The solver families that implement the face type.
    families: ClassVar[frozenset[Family]] = frozenset({"lbm", "finite_volume"})
    # The fewest spatial dimensions that the face is defined on.
    min_dimension: ClassVar[int] = 1

    # The tag that selects the face model in ``FACE_CONFIGS``.
    type: str

    # An LBM sponge behind the face. The finite-volume solver has none and refuses a
    # face that states one.
    absorbing: AbsorbingSponge | None = None

    def states_pressure(self) -> bool:
        """
        Tell whether the face states a state by its pressure.

        Returns:
            ``True`` when the face, or a face nested in it, states a state by its mass,
            velocity and pressure. A physics must be able to close that state
            (:class:`~neurde.physics_schemes.common.capabilities.StatedByPressure`).
        """
        return False

    def lbm_kwargs(self) -> dict[str, Any]:
        """
        Return the constructor keywords of the LBM boundary class.

        Returns:
            The fields of the face that are set, without the type and the sponge.
        """
        return self.model_dump(exclude={"type", "absorbing"}, exclude_none=True)

    def without_sponge(self) -> Self:
        """
        Return this face with its sponge dropped.

        Faces are grouped by what remains.

        Returns:
            A copy of the face with ``absorbing`` set to ``None``.
        """
        return self.model_copy(update={"absorbing": None})


class NestableFace:
    """
    The marker of a face that a ``split`` or ``fixed_strip`` face may hold.

    A face model extends it, beside :class:`BoundaryFace`, to join
    :data:`NESTED_FACE_CONFIGS`.
    """


FACE_CONFIGS = Variants("boundary face", BoundaryFace)
"""The models of a face of ``boundary_conditions`` by ``type``."""

NESTED_FACE_CONFIGS = FACE_CONFIGS.subset("nested face", NestableFace)
"""The faces that a ``split`` or ``fixed_strip`` face holds: those that are nestable."""


def _named(value: object) -> object:
    """A bare type name stands for that type with no keys (``above: reflective``)."""
    return {"type": value} if isinstance(value, str) else value


FaceBC = Annotated[SerializeAsAny[BoundaryFace], BeforeValidator(FACE_CONFIGS.validate)]
"""
One authored face: the model that its ``type`` selects among :data:`FACE_CONFIGS`.

The built-in faces fill the registry and a plugin adds to it.
"""

NestedSpec = Annotated[
    SerializeAsAny[BoundaryFace],
    BeforeValidator(NESTED_FACE_CONFIGS.validate),
    BeforeValidator(_named),
]
"""
What a ``split`` or ``fixed_strip`` face holds on each side.

It is a face that extends :class:`NestableFace`. A bare type name stands for that face
with no keys.
"""


@FACE_CONFIGS.register
class NeumanFace(BoundaryFace):
    """A zero-gradient open face."""

    # The tag that selects this face in ``FACE_CONFIGS``. It builds the LBM ``Neuman`` boundary.
    type: Literal["neuman"] = "neuman"


@FACE_CONFIGS.register
class WallFace(BoundaryFace):
    """
    A stationary no-slip wall on the face.

    The wall uses halfway bounce-back, half a link outside the first fluid row. The
    finite-volume form of a wall is ``reflective`` (slip).
    """

    families = frozenset({"lbm"})
    # The tag that selects this face in ``FACE_CONFIGS``. It builds the LBM ``Wall`` boundary.
    type: Literal["wall"] = "wall"


@FACE_CONFIGS.register
class OutflowFace(BoundaryFace, NestableFace):
    """A boundary-cell copy: the finite-volume form of an open face."""

    families = frozenset({"finite_volume"})
    # The tag that selects this face in ``FACE_CONFIGS``.
    type: Literal["outflow"] = "outflow"


@FACE_CONFIGS.register
class ReflectiveFace(BoundaryFace, NestableFace):
    """A slip wall that flips the normal velocity."""

    families = frozenset({"finite_volume"})
    # The tag that selects this face in ``FACE_CONFIGS``.
    type: Literal["reflective"] = "reflective"


class PeriodicFace(BoundaryFace):
    """Wrap-around ghosts: the resolved finite-volume spec of a periodic axis."""

    families = frozenset({"finite_volume"})
    # The tag of a ghost spec. A case does not author it, because a ``Periodic`` axis
    # resolves to it.
    type: Literal["periodic"] = "periodic"


@FACE_CONFIGS.register
class InletFace(BoundaryFace, NestableFace):
    """
    A freestream inlet.

    The finite-volume solver expands it to a fixed state from ``state`` or from the keys
    below. The LBM solver takes none of them.
    """

    # The tag that selects this face in ``FACE_CONFIGS``. It builds the LBM ``Inlet`` boundary.
    type: Literal["inlet"] = "inlet"
    # The ghost state ``(density, *velocity, pressure)``, in the case's units. It
    # replaces every key below. ``None`` builds the state from them.
    state: tuple[float, ...] | None = None
    # The velocity component along the axis of the face, in the case's units. ``None``
    # takes the freestream speed, else ``mach`` times the sound speed.
    velocity: float | None = None
    # The Mach number that gives the speed with ``specific_heat_ratio``, ``R_specific``
    # and ``temperature``. ``None`` takes the Mach number of the physics.
    mach: float | None = None
    # The density of the ghost state, in the case's units. ``None`` takes the ambient
    # density of the freestream.
    density: float | None = None
    # The temperature of the ghost state, in the case's units. It gives the pressure and
    # the sound speed. ``None`` takes the ambient temperature.
    temperature: float | None = None
    # The pressure of the ghost state, in the case's units. ``None`` takes the ideal-gas
    # pressure of ``density``, ``R_specific`` and ``temperature``.
    pressure: float | None = None
    # The ratio of specific heats that gives the sound speed. ``None`` takes the ratio
    # of the physics.
    specific_heat_ratio: float | None = None
    # The specific gas constant, in the case's units. ``None`` takes the constant of the
    # physics, or 1 when it states none.
    R_specific: float | None = None
    # ``fixed``: the reference mass of the physics is prescribed with the velocity (a
    # supersonic or far-field inlet). ``free``: the mass is that of the first interior
    # node, and only the velocity is prescribed. That is a subsonic inlet, where one
    # characteristic leaves through the face. In a porous medium it is the Darcy flux.
    # The finite-volume solver takes ``free`` too (:class:`FixedVelocityFace`), with the
    # velocity of ``velocity`` or of the freestream and no ``state``.
    mass: Literal["fixed", "free"] = "fixed"

    def states_pressure(self) -> bool:
        """
        Tell whether the inlet states a state by its pressure.

        Returns:
            Always ``True``.
        """
        return True

    def lbm_kwargs(self) -> dict[str, Any]:
        """
        Return the constructor keywords of the LBM inlet.

        Returns:
            ``{"mass_mode": mass}``.

        Raises:
            ValueError: If the face states a key beyond its type and ``mass``.
        """
        stated = super().lbm_kwargs()
        stated.pop("mass")
        if stated:
            raise ValueError(
                f"an LBM inlet takes no keys beyond its type and mass; got "
                f"{sorted(stated)}"
            )
        return {"mass_mode": self.mass}


@FACE_CONFIGS.register
class ConvectiveOutflowFace(BoundaryFace):
    """An Orlanski convective outflow."""

    families = frozenset({"lbm"})
    # The tag that selects this face in ``FACE_CONFIGS``. It builds the LBM ``ConvectiveOutflow`` boundary.
    type: Literal["convective_outflow"] = "convective_outflow"
    # The rule for the convective speed. ``local`` takes the outflow speed of each cell,
    # ``mean`` its mean over the face and ``fixed`` takes ``speed_value``.
    speed: Literal["local", "mean", "fixed"] = "local"
    # The convective speed of ``speed: fixed``, in lattice units.
    speed_value: float = 0.0


@FACE_CONFIGS.register
class CharacteristicOutflowFace(BoundaryFace):
    """A LODI or CBC characteristic outflow."""

    families = frozenset({"lbm"})
    # The tag that selects this face in ``FACE_CONFIGS``. It builds the LBM ``CharacteristicOutflow`` boundary.
    type: Literal["characteristic_outflow"] = "characteristic_outflow"
    # The wave closure. ``lodi`` and ``cbc`` annihilate the incoming waves. The
    # ``_relax`` forms relax the incoming acoustic wave toward ``p_inf``. The ``cbc``
    # forms add transverse terms.
    rhs: Literal["lodi", "lodi_relax", "cbc", "cbc_relax"] = "lodi"
    # The time advance of the face observables: one right-hand-side evaluation (``euler``) or
    # ``rk4``.
    advance: Literal["euler", "rk4"] = "euler"
    # The closure that sets the face populations from the target observables.
    # ``neep_unknown`` rebuilds the inward ones only and ``neep`` rebuilds all.
    # ``equilibrium`` replaces the face and reflects acoustics.
    enforce: Literal["neep_unknown", "neep", "equilibrium"] = "neep_unknown"
    # The far-field pressure of a ``_relax`` rhs, in lattice units. ``None`` takes
    # ``rho_ref R T_ref`` of the reference state of the physics.
    p_inf: float | None = None
    # The dimensionless factor ``sigma`` in the relaxation rate ``K = sigma (1 - Ma^2) c
    # / L`` of Poinsot and Lele.
    relax_sigma: float = 0.25
    # The length ``L`` of the relaxation rate, in cells. ``None`` takes the reference
    # length of the physics, else the extent of the domain normal to the face.
    relax_length: float | None = None
    # Adds the finite-difference viscous term to a ``cbc`` rhs. A ``lodi`` rhs ignores
    # it.
    viscous: bool = False


@FACE_CONFIGS.register
class RiemannOutflowFace(BoundaryFace):
    """
    An outflow that carries waves out and holds the exterior state.

    The waves of the physics leave through the face. The exterior state holds for the
    waves that would come in. ``velocity`` is the velocity of the exterior along the
    outward normal. ``mass`` is its mass observable: its density or, for shallow water,
    its depth.
    """

    families = frozenset({"lbm"})
    # The tag that selects this face in ``FACE_CONFIGS``. It builds the LBM ``RiemannOutflow`` boundary.
    type: Literal["riemann_outflow"] = "riemann_outflow"
    # The velocity of the exterior along the outward normal, in the case's units. A
    # positive value leaves the domain. It has no default.
    velocity: float
    # The mass of the exterior, in the case's units. ``None`` takes the mass of the
    # initial condition, else the reference mass of the physics, else 1.
    mass: float | None = None


@FACE_CONFIGS.register
class PressureOutletFace(BoundaryFace):
    """
    A fixed-mass or fixed-pressure outlet.

    ``mass`` is the mass observable of the physics: its density or, for shallow water,
    its depth.
    """

    families = frozenset({"lbm"})
    # The tag that selects this face in ``FACE_CONFIGS``. It builds the LBM ``PressureOutlet`` boundary.
    type: Literal["pressure_outlet"] = "pressure_outlet"
    # The mass of the outlet, in the frame of the initial condition. With neither a mass
    # nor a ``pressure``, the face takes the rest state of the physics, where it has
    # one.
    mass: float | None = None
    # The pressure of the outlet. The face converts it to a mass with the equation of
    # state. A physics with no pressure, such as shallow water, refuses it.
    pressure: float | None = None
    # The temperature of the face, in the frame of the initial condition. ``None`` takes
    # the rest-state temperature, else that of the initial condition, else the mean of
    # the first interior plane.
    temperature: float | None = None
    # The lowest relaxation time of the populations at the face node, at least 0.5. A
    # faster collision is slowed there. 0.5 leaves the node as it is.
    tau_floor: float = Field(default=PRESSURE_OUTLET_TAU_FLOOR, ge=0.5)
    # ``equilibrium`` resets the corners of the face to the learned closure equilibria. ``face``
    # applies the unknown set of a flat face at the corners too.
    corner_mode: Literal["equilibrium", "face"] = "equilibrium"
    # The axes that the face treats as periodic when it classifies corners. ``None``
    # takes the axes that the stream of the solver wraps.
    periodic_dimensions: tuple[int, ...] | None = None

    @model_validator(mode="after")
    def _mass_or_pressure(self) -> PressureOutletFace:
        if self.mass is not None and self.pressure is not None:
            raise ValueError("a pressure outlet states a mass or a pressure, not both")
        return self


@FACE_CONFIGS.register
class RobinFace(BoundaryFace):
    """
    A Robin (flux plus first-order reaction) wall on the energy population.

    It states a heat flux ``wall_flux`` and a relaxation ``reaction_rate`` toward
    ``equilibrium_temperature``. A run without an energy population refuses it.
    """

    families = frozenset({"lbm"})
    # The tag that selects this face in ``FACE_CONFIGS``. It builds the LBM ``Robin`` boundary.
    type: Literal["robin"] = "robin"
    # The flux ``F`` of temperature in ``-D dT/dn = F``, into the fluid, in the case's
    # units (temperature times speed, K m/s in SI). 0 is adiabatic. The face ignores it
    # when ``reaction_rate`` is set.
    wall_flux: float = 0.0
    # The speed ``k_r`` in the case's units (m/s in SI), with ``F = k_r (T_eq - T)``.
    # ``None`` uses ``wall_flux``.
    reaction_rate: float | None = None
    # The temperature ``T_eq`` of the reaction, in the case's units. A ``reaction_rate``
    # requires it.
    equilibrium_temperature: float | None = None
    # Li's dimensionless distance ``d`` from the face to the grid node, in ``(0, 1]``.
    # 0.5 is halfway.
    face_distance: float = Field(default=0.5, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _reaction_needs_an_equilibrium(self) -> RobinFace:
        if self.reaction_rate is not None and self.equilibrium_temperature is None:
            raise ValueError("a reaction_rate needs an equilibrium_temperature")
        return self


@FACE_CONFIGS.register
class FixedStateFace(BoundaryFace, NestableFace):
    """A Dirichlet primitive state ``(rho, *u, p)``."""

    families = frozenset({"finite_volume"})
    # The tag that selects this face in ``FACE_CONFIGS``.
    type: Literal["fixed_state"] = "fixed_state"
    # The ghost state ``(mass, *velocity, pressure)``, in the case's units. It has one
    # velocity entry for each spatial dimension.
    state: tuple[float, ...] = Field(min_length=3)

    def states_pressure(self) -> bool:
        """
        Tell whether the face states a state by its pressure.

        Returns:
            Always ``True``.
        """
        return True


class FixedVelocityFace(BoundaryFace):
    """
    A velocity stated on the face, with the mass and temperature of the next cell.

    The mass and the temperature are those of the cell beside the face. It is the
    finite-volume inlet of ``mass: free`` (:class:`InletFace`), a subsonic inflow of a
    fixed flux. In a porous medium the velocity is the superficial one, the Darcy flux.
    An inlet resolves to it, and a case does not author it.
    """

    families = frozenset({"finite_volume"})
    # The tag of a ghost spec. A case does not author it, because an inlet with ``mass:
    # free`` resolves to it.
    type: Literal["fixed_velocity"] = "fixed_velocity"
    # The velocity components of the ghost, in the case's units. In a porous medium they
    # are the superficial velocity.
    velocity: tuple[float, ...] = Field(min_length=1)


@FACE_CONFIGS.register
class FixedStripFace(BoundaryFace, NestableFace):
    """
    A Dirichlet state on a band of the face, ``fallback`` elsewhere.

    The band is a range of the tangent coordinate of the face, from ``coord_min`` to
    ``coord_max``.
    """

    families = frozenset({"finite_volume"})
    min_dimension = 2
    # The tag that selects this face in ``FACE_CONFIGS``.
    type: Literal["fixed_strip"] = "fixed_strip"
    # The start of the band along the tangent coordinate of the face, in the case's
    # length units.
    coord_min: float
    # The end of the band, as above.
    coord_max: float
    # The ghost state inside the band, ``(mass, *velocity, pressure)`` in the case's
    # units.
    state: tuple[float, ...] = Field(min_length=3)
    # The face outside the band. The default is ``outflow``.
    fallback: NestedSpec = OutflowFace(type="outflow")

    def states_pressure(self) -> bool:
        """
        Tell whether the face states a state by its pressure.

        Returns:
            Always ``True``.
        """
        return True


@FACE_CONFIGS.register
class SplitFace(BoundaryFace, NestableFace):
    """Two specs split at a threshold of the tangent coordinate of the face."""

    families = frozenset({"finite_volume"})
    min_dimension = 2
    # The tag that selects this face in ``FACE_CONFIGS``.
    type: Literal["split"] = "split"
    # The tangent coordinate of the face where it splits, in the case's length units.
    threshold: float
    # The face where the tangent coordinate is at most ``threshold``.
    below_or_equal: NestedSpec
    # The face where the tangent coordinate is above ``threshold``.
    above: NestedSpec

    def states_pressure(self) -> bool:
        """
        Tell whether either side of the split states a state by its pressure.

        Returns:
            ``True`` when ``below_or_equal`` or ``above`` states a state by its
            pressure.
        """
        return self.below_or_equal.states_pressure() or self.above.states_pressure()


@FACE_CONFIGS.register
class MovingMachShockFace(BoundaryFace, NestableFace):
    """A time-dependent inclined shock front (the top of the double-Mach reflection)."""

    families = frozenset({"finite_volume"})
    min_dimension = 2
    # The tag that selects this face in ``FACE_CONFIGS``.
    type: Literal["moving_mach_shock"] = "moving_mach_shock"
    # The ghost state ``(mass, *velocity, pressure)`` where the tangent coordinate is
    # above the front, in the case's units.
    preshock: tuple[float, ...] = Field(min_length=3)
    # The ghost state where the tangent coordinate is at most the front, in the case's
    # units.
    postshock: tuple[float, ...] = Field(min_length=3)
    # The position of the front along the face at time 0, in the case's length units. It
    # includes the normal offset and the ``tan(theta)`` geometry.
    front0: float
    # The angle ``theta`` of the front, in degrees. The front moves along the face at
    # ``shock_normal_speed / sin(theta)``.
    shock_angle_deg: float
    # The speed ``Us`` in ``s(t) = front0 + Us t / sin(theta)``, in the case's velocity
    # units.
    shock_normal_speed: float
    # The fraction of a time step that the face adds to the time at which it places the
    # front.
    time_offset_fraction: float = 0.0
    # The width in cells of the tanh layer that blends the two states. 0 is a hard cut.
    transition_cells: float = 0.0

    def states_pressure(self) -> bool:
        """
        Tell whether the face states a state by its pressure.

        Returns:
            Always ``True``.
        """
        return True


type GhostSpec = BoundaryFace
"""
A face as the finite-volume solver evaluates it: what ``FaceBC`` resolves to.

It is a :class:`BoundaryFace`. The resolved ones are not authored, so the two that a
case cannot name (``periodic``, ``fixed_velocity``) are not in :data:`FACE_CONFIGS`.
"""


class AxisFaces(_Spec):
    """The two faces of one axis."""

    # The face at the minimum coordinate of the axis. ``None`` states none. A
    # finite-volume run needs both faces of an axis.
    low: FaceBC | None = None
    # The face at the maximum coordinate of the axis, as above.
    high: FaceBC | None = None


class PeriodicAxes(_Spec):
    """The axes the domain wraps around."""

    # The names of the wrapped axes. An axis listed here takes no ``low`` or ``high``
    # face.
    axes: tuple[AxisName, ...] = Field(min_length=1)


@dataclass(frozen=True, slots=True)
class DomainFace:
    """
    One outer face and what the case states there.

    Args:
        face: The position of the face: its axis and side.
        spec: The boundary condition that the case states on the face.
    """

    face: FaceSpec
    spec: FaceBC

    def lbm_kwargs(self) -> dict[str, Any]:
        """
        Return the keywords of the LBM boundary class that this face builds.

        Returns:
            The constructor keywords of ``spec``.
        """
        return self.spec.lbm_kwargs()


class BoundaryConditions(_Spec):
    """
    The domain boundary of a case: ``Periodic`` axes and per-axis faces.

    Examples:
        >>> from neurde.api.boundaries import (
        ...     AxisFaces,
        ...     BoundaryConditions,
        ...     NeumanFace,
        ... )
        >>> open_x = AxisFaces(low=NeumanFace(), high=NeumanFace())
        >>> channel = BoundaryConditions(Periodic={"axes": ["y"]}, x=open_x)
        >>> channel.periodic_axes, channel.non_periodic_axes(2)
        ((1,), (0,))

        A periodic axis takes no face:

        >>> from pydantic import ValidationError
        >>> try:
        ...     BoundaryConditions(Periodic={"axes": ["x"]}, x=open_x)
        ... except ValidationError as error:
        ...     print(error.errors()[0]["msg"])
        Value error, boundary_conditions.x cannot be set when x is periodic
    """

    # The wrapped axes. ``None`` wraps no axis.
    Periodic: PeriodicAxes | None = None
    # The faces of the x axis. ``None`` states none. A periodic axis takes none.
    x: AxisFaces | None = None
    # The faces of the y axis, as above.
    y: AxisFaces | None = None
    # The faces of the z axis, as above.
    z: AxisFaces | None = None

    @model_validator(mode="after")
    def _a_periodic_axis_has_no_faces(self) -> BoundaryConditions:
        for axis in self.periodic_axes:
            name = SPATIAL_AXIS_NAMES[axis]
            if getattr(self, name) is not None:
                raise ValueError(
                    f"boundary_conditions.{name} cannot be set when {name} is periodic"
                )
        return self

    @property
    def periodic_axes(self) -> tuple[int, ...]:
        """The 0-based indices of the periodic axes."""
        if self.Periodic is None:
            return ()
        return tuple(SPATIAL_AXIS_NAMES.index(name) for name in self.Periodic.axes)

    def non_periodic_axes(self, n_spatial_dims: int) -> tuple[int, ...]:
        """
        Return the axes that the domain does not wrap.

        Args:
            n_spatial_dims: The number of leading axes to consider.

        Returns:
            The 0-based indices of the first ``n_spatial_dims`` axes that are not
            periodic.
        """
        return tuple(
            axis for axis in range(n_spatial_dims) if axis not in self.periodic_axes
        )

    @property
    def is_periodic(self) -> bool:
        """Whether any axis is periodic."""
        return self.Periodic is not None

    @property
    def is_empty(self) -> bool:
        """Whether the case states no boundary at all."""
        return self.Periodic is None and not (self.x or self.y or self.z)

    def faces(self, n_spatial_dims: int) -> tuple[DomainFace, ...]:
        """
        List the faces that the case states.

        Args:
            n_spatial_dims: The number of spatial dimensions: 1, 2 or 3.

        Returns:
            The faces on the first ``n_spatial_dims`` axes, in axis order, with ``low``
            before ``high``.

        Raises:
            ValueError: If ``n_spatial_dims`` is not 1, 2 or 3.
        """
        if n_spatial_dims not in (1, 2, 3):
            raise ValueError(f"n_spatial_dims must be 1, 2 or 3; got {n_spatial_dims}")
        found: list[DomainFace] = []
        for axis, name in enumerate(SPATIAL_AXIS_NAMES[:n_spatial_dims]):
            block: AxisFaces | None = getattr(self, name)
            if block is None:
                continue
            for side in FACE_SIDES:
                spec: FaceBC | None = getattr(block, side)
                if spec is not None:
                    found.append(DomainFace(FaceSpec(axis=axis, side=side), spec))
        return tuple(found)

    def inlet_axes(self) -> list[int]:
        """
        Return the axes that have an inlet face.

        Returns:
            The 0-based axes, in axis order, each once.
        """
        axes: list[int] = []
        for domain_face in self.faces(3):
            if domain_face.spec.type == "inlet" and domain_face.face.axis not in axes:
                axes.append(domain_face.face.axis)
        return axes

    def states_pressure(self, n_spatial_dims: int) -> bool:
        """
        Tell whether any face states a state by its pressure.

        A fixed state, an inlet, a strip, a shock front or a split that holds one states
        a state by its pressure.

        Args:
            n_spatial_dims: The number of spatial dimensions: 1, 2 or 3.

        Returns:
            ``True`` when any face on the first ``n_spatial_dims`` axes states a state
            by its pressure.
        """
        return any(
            domain_face.spec.states_pressure()
            for domain_face in self.faces(n_spatial_dims)
        )

    def sponge_faces(self, n_spatial_dims: int) -> Iterator[DomainFace]:
        """
        Select the faces that carry an absorbing sponge.

        Args:
            n_spatial_dims: The number of spatial dimensions: 1, 2 or 3.

        Returns:
            An iterator over the faces on the first ``n_spatial_dims`` axes whose spec
            has a sponge.
        """
        return (
            domain_face
            for domain_face in self.faces(n_spatial_dims)
            if domain_face.spec.absorbing is not None
        )


def dump_boundary_conditions_attr(bc: BoundaryConditions) -> str:
    """
    Serialize the boundary conditions for a rollout file attribute.

    Args:
        bc: The boundary conditions.

    Returns:
        The JSON text of the plain boundary conditions.
    """
    return json.dumps(to_plain_value(bc))


def load_boundary_conditions_attr(
    attrs: Mapping[str, Any] | None,
) -> BoundaryConditions | None:
    """
    Read the boundary conditions that a rollout file records.

    Args:
        attrs: The attributes of the rollout file, or ``None``.

    Returns:
        The boundary conditions, or ``None`` when ``attrs`` is ``None`` or has no
        record.
    """
    if attrs is None or BOUNDARY_CONDITIONS_ATTR not in attrs:
        return None
    raw = attrs[BOUNDARY_CONDITIONS_ATTR]
    if isinstance(raw, bytes):
        raw = raw.decode()
    return BoundaryConditions.model_validate_json(raw)
