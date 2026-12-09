# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The freestream of a case: its Mach and Reynolds closure, and the inlet ghosts.

The file closes the freestream on the authored parameters. A Mach number and a Reynolds
number give ``reference.velocity`` and the transport coefficients. The file also reads
the freestream speed and state, and it expands an ``inlet`` face into a ``fixed_state`` or
``fixed_velocity`` ghost.

The ``parameters`` hooks of the physics groups share this closure, and the compose step,
the finite-volume boundary resolution, the initializers and the LBM inlet read the speed and the
state. It is separate from every physics so that all of them use the same closure.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from torch import Tensor

from neurde.config.common.boundary_conditions import (
    FaceSpec,
    FiniteVolumeBoundaryConditionError,
    FixedStateFace,
    FixedVelocityFace,
    InletFace,
)
from neurde.utils.scalar import as_float, as_float_or_none

if TYPE_CHECKING:
    from neurde.physics_schemes.base.physics import BasePhysics
    from neurde.physics_schemes.base.physics_parameters import BasePhysicsParameters

FreestreamHold = Literal["reynolds", "viscosity"]


def resolve_freestream_hold(params: Mapping[str, object]) -> FreestreamHold:
    """
    Read which freestream driver stays fixed when the Mach number or the length drives.

    Args:
        params: The authored physics parameters. The key ``freestream_hold`` selects the
            driver. A missing or empty key means ``reynolds``.

    Returns:
        ``reynolds`` or ``viscosity``, in lower case.

    Raises:
        ValueError: If the value is neither ``reynolds`` nor ``viscosity``.
    """
    hold = str(params.get("freestream_hold", "reynolds") or "reynolds").lower()
    if hold not in ("reynolds", "viscosity"):
        raise ValueError(
            f"freestream_hold must be 'reynolds' or 'viscosity'; got {hold!r}"
        )
    return hold  # type: ignore[return-value]


# Reads and rebuilds whichever physics' authored parameters model it is handed.
def with_reference_length(vars: Any, length: float) -> Any:  # noqa: ANN401
    """
    Return a copy of the parameters with ``reference.length`` set.

    The Mach and Reynolds closure needs the length, so the caller sets it first.

    Args:
        vars: The authored parameters model of a physics. Its ``reference`` must exist.
        length: The reference length, in the case's length units.

    Returns:
        The copy of ``vars``. The argument is not changed.

    Raises:
        KeyError: If ``vars.reference`` is ``None``.
    """
    reference = vars.reference
    if reference is None:
        raise KeyError("freestream closure requires parameters.reference")
    return vars.model_copy(
        update={"reference": reference.model_copy(update={"length": length})}
    )


def freestream_speed(physics: BasePhysics[Any]) -> float:
    """
    Return the freestream speed in the case's units, whichever units the context is in.

    The speed is ``reference.velocity`` where the physics states one. The compose step
    or the freestream closure sets it. Otherwise the speed is the derived
    ``velocity_init`` of the physics, such as the Mach number times the sound speed or the
    Froude number times the celerity.

    Args:
        physics: The built physics. Its context holds the case's parameters.

    Returns:
        The speed. If the parameter is a tensor, the first element is the speed.

    Raises:
        KeyError: If the parameters state neither ``velocity`` nor ``velocity_init``.
    """
    params = physics.context.physics_parameters.case
    v = params.by_name("velocity")
    if v is None:
        v = params.by_name("velocity_init")
    if v is None:
        raise KeyError("freestream speed is unset on physics parameters")
    if isinstance(v, Tensor):
        return float(v.detach().reshape(-1)[0].item())
    return float(v)


def _closed_freestream(
    *,
    mach: float,
    specific_heat_ratio: float,
    r_specific: float,
    temperature: float,
    length: float | None,
    density: float | None,
    hold: FreestreamHold,
    reynolds: float | None,
    kinematic_viscosity: float | None,
) -> dict[tuple[str, ...], float | str]:
    """
    Compute the leaves that the freestream closure sets, on plain numbers.

    The freestream speed is ``u_inf = Ma sqrt(gamma R T)``. With a positive length ``L``,
    the hold closes the transport. The hold ``reynolds`` sets
    ``kinematic_viscosity = u_inf L / Re`` and ``dynamic_viscosity = rho_ref nu``. Here
    ``rho_ref`` is the reference density, and it is one when the case states none. The
    hold ``viscosity`` sets ``reynolds = u_inf L / nu``, which is zero if ``u_inf`` is zero.
    If ``u_inf`` is zero under the hold ``reynolds``, the closure uses the speed
    ``0.01 sqrt(gamma R T)`` in its place.

    Args:
        mach: The freestream Mach number ``Ma``.
        specific_heat_ratio: The ratio ``gamma``.
        r_specific: The specific gas constant ``R``.
        temperature: The reference temperature ``T``.
        length: The reference length ``L``. The transport closes only if it is positive.
        density: The reference density. ``None`` means one.
        hold: The driver that stays fixed.
        reynolds: The Reynolds number ``Re``. The hold ``reynolds`` requires it.
        kinematic_viscosity: The viscosity ``nu``. The hold ``viscosity`` requires it.

    Returns:
        The leaves by parameter path. The key ``("freestream_hold",)`` and the key
        ``("reference", "velocity")`` are always present.

    Raises:
        KeyError: If the hold needs ``reynolds`` or ``kinematic_viscosity`` and it is
            ``None``.
        ValueError: If the hold is ``viscosity`` and ``kinematic_viscosity`` is not
            positive.
    """
    cs = (specific_heat_ratio * r_specific * temperature) ** 0.5
    u_inf = mach * cs
    closed: dict[tuple[str, ...], float | str] = {
        ("freestream_hold",): hold,
        ("reference", "velocity"): u_inf,
    }
    if length is None or length <= 0:
        return closed
    closed[("reference", "length")] = length
    if hold == "reynolds":
        if reynolds is None:
            raise KeyError("freestream_hold='reynolds' requires parameters.reynolds")
        u_eff = u_inf if abs(u_inf) > 0 else cs * 0.01
        nu = u_eff * length / reynolds
        closed[("kinematic_viscosity",)] = nu
        closed[("dynamic_viscosity",)] = nu if density is None else density * nu
        return closed
    if kinematic_viscosity is None:
        raise KeyError(
            "freestream_hold='viscosity' requires parameters.kinematic_viscosity"
        )
    if kinematic_viscosity <= 0:
        raise ValueError(
            "kinematic_viscosity must be positive when freestream_hold='viscosity'"
        )
    closed[("reynolds",)] = (
        u_inf * length / kinematic_viscosity if abs(u_inf) > 0 else 0.0
    )
    return closed


# Reads and rebuilds whichever physics' authored parameters model it is handed.
def apply_freestream_closure(
    vars: Any,  # noqa: ANN401
    *,
    hold: FreestreamHold | None = None,
) -> Any:  # noqa: ANN401
    """
    Close the freestream on the authored parameters of a case.

    The closure is ``_closed_freestream``, with ``L`` as ``reference.length``. The
    function returns the parameters that the case is built with and does not write into
    the solver. The group hook runs before the physics freezes its parameters, so the
    function works on the validated model.

    Args:
        vars: The validated parameters model of a physics, or ``None``.
        hold: The freestream driver that stays fixed. ``None`` reads ``freestream_hold``
            from ``vars``.

    Returns:
        A copy of ``vars`` with the closed leaves set. The function returns ``vars``
        unchanged if it is ``None`` or has no Mach number.

    Raises:
        KeyError: If ``vars.reference.temperature`` is missing.
    """
    if vars is None or vars.mach is None:
        return vars
    reference = vars.reference
    if reference is None or reference.temperature is None:
        raise KeyError("freestream closure needs parameters.reference.temperature")
    r_specific = getattr(vars, "R_specific", None)
    closed = _closed_freestream(
        mach=as_float(vars.mach),
        specific_heat_ratio=as_float(vars.specific_heat_ratio),
        r_specific=1.0 if r_specific is None else as_float(r_specific),
        temperature=as_float(reference.temperature),
        length=as_float_or_none(reference.length),
        density=as_float_or_none(getattr(reference, "density", None)),
        hold=hold or resolve_freestream_hold({"freestream_hold": vars.freestream_hold}),
        reynolds=as_float_or_none(getattr(vars, "reynolds", None)),
        kinematic_viscosity=as_float_or_none(
            getattr(vars, "kinematic_viscosity", None)
        ),
    )
    update = {path[0]: value for path, value in closed.items() if len(path) == 1}
    update["reference"] = reference.model_copy(
        update={path[1]: value for path, value in closed.items() if len(path) == 2}
    )
    return vars.model_copy(update=update)


@dataclass(frozen=True, slots=True)
class FreestreamContext:
    """
    The ambient observables that turn a ``type: inlet`` face into a ``fixed_state`` one.

    The speed is ``velocity`` when it is set, which is ``reference.velocity`` after the
    freestream closure. Otherwise the speed is ``mach * sqrt(gamma * R_specific *
    temperature)``, the ideal-gas form of :func:`apply_freestream_closure`.

    Args:
        spatial_dim: The number of spatial dimensions of the case.
        density: The ambient density, in the case's units.
        temperature: The ambient temperature, in the case's units.
        velocity: The freestream speed, in the case's units. ``None`` means that the
            speed follows from ``mach``.
        mach: The freestream Mach number. ``None`` means that it is not stated.
        gamma: The specific heat ratio. ``None`` means that it is not stated.
        gas_constant: The specific gas constant ``R_specific``, in the case's units.
    """

    spatial_dim: int
    density: float = 1.0
    temperature: float = 1.0
    velocity: float | None = None
    mach: float | None = None
    gamma: float | None = None
    gas_constant: float = 1.0


def freestream_context_from_mappings(
    *,
    spatial_dim: int,
    parameters: Mapping[str, Any] | None = None,
    reference: Mapping[str, Any] | None = None,
) -> FreestreamContext:
    """
    Build the freestream observables from the ``parameters`` and ``reference`` maps.

    For the density and the temperature, a key in ``reference`` takes precedence over the
    same key in ``parameters``. A missing key gives the default of
    :class:`FreestreamContext`.

    Args:
        spatial_dim: The number of spatial dimensions of the case.
        parameters: The authored physics parameters. ``None`` means none.
        reference: The ``reference`` subsection of the parameters. ``None`` means none.

    Returns:
        The freestream observables.
    """
    sp = dict(parameters or {})
    ref = dict(reference or {})
    density = float(ref.get("density", sp.get("density", 1.0)))
    temperature = float(ref.get("temperature", sp.get("temperature", 1.0)))
    velocity_raw = ref.get("velocity")
    mach_raw = sp.get("mach")
    gamma_raw = sp.get("specific_heat_ratio")
    r_raw = sp.get("R_specific", 1.0)
    return FreestreamContext(
        spatial_dim=spatial_dim,
        density=density,
        temperature=temperature,
        velocity=None if velocity_raw is None else float(velocity_raw),
        mach=None if mach_raw is None else float(mach_raw),
        gamma=None if gamma_raw is None else float(gamma_raw),
        gas_constant=float(r_raw),
    )


def freestream_context_from_physics(
    physics: Mapping[str, Any],
    *,
    spatial_dim: int,
) -> FreestreamContext:
    """
    Read the freestream that an authored ``physics`` block states.

    Args:
        physics: The authored ``physics`` block of a case. Its ``parameters`` and the
            ``reference`` of those parameters give the freestream.
        spatial_dim: The number of spatial dimensions of the case.

    Returns:
        The freestream observables.
    """
    parameters = physics.get("parameters")
    if not isinstance(parameters, Mapping):
        parameters = None
    reference = None if parameters is None else parameters.get("reference")
    return freestream_context_from_mappings(
        spatial_dim=spatial_dim,
        parameters=parameters,
        reference=reference if isinstance(reference, Mapping) else None,
    )


def freestream_context_from_parameters(
    parameters: BasePhysicsParameters,
    *,
    spatial_dim: int,
) -> FreestreamContext:
    """
    Read the freestream from the parameters of a built physics and their reference.

    Args:
        parameters: The parameters of the physics.
        spatial_dim: The number of spatial dimensions of the case.

    Returns:
        The freestream observables.
    """
    return freestream_context_from_mappings(
        spatial_dim=spatial_dim,
        parameters=parameters.as_mapping(),
        reference=parameters.reference.as_mapping(),
    )


def _inlet_speed(
    inlet: InletFace,
    freestream: FreestreamContext,
    *,
    label: str,
) -> float:
    if inlet.velocity is not None:
        return inlet.velocity
    if freestream.velocity is not None:
        return freestream.velocity
    mach = inlet.mach if inlet.mach is not None else freestream.mach
    temperature = (
        inlet.temperature if inlet.temperature is not None else freestream.temperature
    )
    gamma = (
        inlet.specific_heat_ratio
        if inlet.specific_heat_ratio is not None
        else freestream.gamma
    )
    gas_constant = (
        inlet.R_specific if inlet.R_specific is not None else freestream.gas_constant
    )
    if mach is not None and gamma is not None:
        return mach * (gamma * gas_constant * temperature) ** 0.5
    raise FiniteVolumeBoundaryConditionError(
        f"{label} type 'inlet' needs explicit 'state', 'velocity', or freestream "
        "observables (reference.velocity or mach + specific_heat_ratio + temperature)"
    )


def inlet_ghost(
    inlet: InletFace,
    *,
    face: FaceSpec,
    freestream: FreestreamContext,
    label: str,
) -> FixedStateFace | FixedVelocityFace:
    """
    Build the ghost that an inlet face stands for.

    The ghost is the fixed state of ``state`` or of the freestream observables. With
    ``mass: free``, the ghost is the fixed velocity of ``velocity`` or of the freestream,
    along the normal of the face. The mass is then the mass of the adjacent cell.

    Args:
        inlet: The ``inlet`` face of the case.
        face: The face that the inlet sits on. Its ``axis`` is the normal.
        freestream: The ambient observables that fill what the inlet does not state.
        label: The name of the face, for error messages.

    Returns:
        A ``fixed_velocity`` face with ``mass: free``. Otherwise a ``fixed_state`` face
        with the state ``(density, *velocity, pressure)``.

    Raises:
        FiniteVolumeBoundaryConditionError: If ``face.axis`` is not below the spatial dimension,
            or if the inlet states ``mass: free`` and a state.
    """
    spatial_dim = freestream.spatial_dim
    if face.axis >= spatial_dim:
        raise FiniteVolumeBoundaryConditionError(
            f"{label} inlet face axis {face.axis} exceeds spatial_dim={spatial_dim}"
        )
    if inlet.mass == "free":
        if inlet.state is not None:
            raise FiniteVolumeBoundaryConditionError(
                f"{label} inlet states mass: free and a state; a free mass is the "
                "interior's, so the inlet states its velocity"
            )
        velocity = [0.0] * spatial_dim
        velocity[face.axis] = _inlet_speed(inlet, freestream, label=label)
        return FixedVelocityFace(type="fixed_velocity", velocity=tuple(velocity))
    if inlet.state is not None:
        return FixedStateFace(type="fixed_state", state=inlet.state)

    density = inlet.density if inlet.density is not None else freestream.density
    temperature = (
        inlet.temperature if inlet.temperature is not None else freestream.temperature
    )
    # The ideal-gas pressure of the freestream, in the case's units: with R = 1 (the
    # solver's own) this is the `T = p / rho` the ghost state recovers.
    gas_constant = (
        inlet.R_specific if inlet.R_specific is not None else freestream.gas_constant
    )
    pressure = (
        inlet.pressure
        if inlet.pressure is not None
        else density * gas_constant * temperature
    )
    velocity = [0.0] * spatial_dim
    velocity[face.axis] = _inlet_speed(inlet, freestream, label=label)
    return FixedStateFace(type="fixed_state", state=(density, *velocity, pressure))
