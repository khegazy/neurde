# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Sample the exact field of the layered and homogeneous acoustic cases.

The cases are the ones of [@Xia2022], solved in :mod:`neurde.reference.acoustic`.
The file re-reads the case YAML of the run, as a Riemann overlay reads its
``initial_conditions`` (:func:`neurde.reference.group.riemann_cases`). It builds the
matching :class:`~neurde.reference.acoustic.LayeredHalfSpace` and
:class:`~neurde.reference.acoustic.Emitter` objects. It then samples the field at the
physical time of the rollout.

``neurde.reference.group`` loads ``simulations.<group>.reference`` and calls its
``sample_field`` for a rollout on two or more axes. The file is separate because the
loader looks for the mesh overlay of a group in this module and nowhere else. The solver
itself lives in :mod:`neurde.reference.acoustic`.

The file covers a uniform medium (``xia-homogeneous``) and one flat interface along the
first grid axis (``xia-layered``). For every other case ``sample_field`` returns
``None``. One such case is a medium read from files (``xia-marmousi``,
:class:`AcousticFieldMedium`). The others are a dipping interface, a medium laid along
the second axis and a medium with more than one interface. The files case would need
:func:`neurde.reference.acoustic.fdtd`, driven by the same rasterized sound-speed field.
It is not wired up here. :func:`~neurde.reference.acoustic.solve` covers at most one
interface.

The function returns the ``density`` channel of the physics, so a rollout compares with
it without further conversion. The exact field is the pressure ``p = c(x)^2 rho'(x)``
(``docs/utils/acoustic-reference.qmd``). The function divides it by ``c^2`` of the local
layer and adds back ``rho0`` of that layer. A Riemann overlay returns primitives on the
mesh of the rollout in the same way.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
import yaml
from neurde.api.config import Project
from neurde.api.core import velocity_set
from neurde.api.reference import (
    Emitter,
    Interface,
    Layer,
    LayeredHalfSpace,
    solve,
    viscous_monopole,
)
from torch import Tensor

_RICKER_GAIN = "ricker"
_SOURCE_REACH_WIDTHS = 6.0
_MIN_REACH = 8


def _lattice_theta_0(defaults: Sequence[object]) -> float | None:
    """Return ``theta_0`` of the lattice that ``defaults`` names, or ``None``."""
    for entry in defaults:
        if isinstance(entry, dict) and "/lattice" in entry:
            name = str(entry["/lattice"]).upper()
            return float(velocity_set(name).reference_temperature)
    return None


def _layer_from_block(
    block: dict[str, Any],
    *,
    reference_density: float,
    ambient_viscosity: float | None,
) -> Layer:
    """Build a ``Layer`` from one entry of the ``layers`` list of a medium."""
    density = block.get("density")
    viscosity = block.get("kinematic_viscosity")
    if viscosity is None:
        if ambient_viscosity is None:
            raise ValueError("a layer with no kinematic_viscosity needs the case's own")
        viscosity = ambient_viscosity
    return Layer(
        sound_speed=float(block["fluid_sound_speed"]),
        density=reference_density if density is None else float(density),
        longitudinal_viscosity=2.0 * float(viscosity),
    )


def _medium(case: dict[str, Any], *, dx: float, dt: float) -> LayeredHalfSpace | None:
    """
    Build the medium of a case as a ``LayeredHalfSpace``.

    Args:
        case: The case YAML, as a mapping.
        dx: The cell size, in the case's length units.
        dt: The time step, in the case's time units.

    Returns:
        The medium. It is ``None`` when the medium is a field, which has no closed form.
        It is also ``None`` when the layout is one that ``solve`` does not cover.
    """
    physics = (case.get("physics") or {}).get("parameters") or {}
    reference = physics.get("reference") or {}
    if "density" not in reference:
        return None
    reference_density = float(reference["density"])
    ambient_viscosity = physics.get("kinematic_viscosity")
    medium = physics.get("medium")
    if medium is None:
        if ambient_viscosity is None:
            return None
        theta_0 = _lattice_theta_0(case.get("defaults") or [])
        if theta_0 is None:
            return None
        sound_speed = math.sqrt(theta_0) * dx / dt
        return LayeredHalfSpace(
            top=Layer(sound_speed, reference_density, 2.0 * float(ambient_viscosity))
        )
    if not isinstance(medium, dict) or "layers" not in medium:
        return None  # a field medium (`AcousticFieldMedium`): no closed form here
    if medium.get("axis", 0) != 0 or medium.get("dip", 0.0) != 0.0:
        return None  # `solve` lays its depth along the first axis, flat
    layers = [
        _layer_from_block(
            block,
            reference_density=reference_density,
            ambient_viscosity=ambient_viscosity,
        )
        for block in medium["layers"]
    ]
    interfaces = medium.get("interfaces") or []
    if len(layers) == 1:
        return LayeredHalfSpace(top=layers[0])
    if len(layers) == 2:
        return LayeredHalfSpace(
            top=layers[0],
            interface=Interface(depth=float(interfaces[0]) / dx, bottom=layers[1]),
        )
    return None  # more than one interface: `solve` covers at most one


def _emitters(case: dict[str, Any], *, dx: float, top: Layer) -> list[Emitter] | None:
    """
    Build the sources of a case as emitters in the top layer.

    Args:
        case: The case YAML, as a mapping.
        dx: The cell size, in the case's length units.
        top: The top layer. All emitters of ``solve`` sit in it.

    Returns:
        The emitters. It is ``None`` when the sources are not Ricker monopoles.
    """
    forcing = (case.get("physics") or {}).get("forcing_term") or {}
    if forcing.get("type") != "multipole_sources":
        return None
    sources = forcing.get("sources") or []
    if not sources:
        return None
    emitters: list[Emitter] = []
    for source in sources:
        if source.get("type") != "monopole":
            return None
        gain = (source.get("drive") or {}).get("gain") or {}
        if gain.get("type") != _RICKER_GAIN:
            return None
        frequency = float(gain["frequency"])
        delay = float(gain["delay"]) if "delay" in gain else 1.5 / frequency
        # The reference is on the cell index grid, where cell j is at j: a source put in a
        # cell is that index, and a position from the corner of the box is half a cell on.
        position = source["position"]
        depth, lateral = (
            (float(c) for c in position["cell"])
            if isinstance(position, dict)
            else (float(c) / dx - 0.5 for c in position)
        )
        width = float(source["width"]) / dx
        reach = max(_MIN_REACH, math.ceil(_SOURCE_REACH_WIDTHS * width))
        emitters.extend(
            viscous_monopole(
                depth,
                frequency,
                amplitude=float(source["amplitude"]),
                width=width,
                layer=top,
                reach=reach,
                lateral=lateral,
                shift=0.0,
                dx=dx,
                periods=delay * frequency,
            )
        )
    return emitters


def _medium_grid(
    half_space: LayeredHalfSpace, *, shape: tuple[int, int]
) -> tuple[Tensor, Tensor]:
    """
    Rasterize the sound speed and the density of a half space on a grid of nodes.

    A node past the interface is in the bottom layer, as ``solve`` itself reads it
    (``LayeredHalfSpace.rasterize``).

    Args:
        half_space: The medium to rasterize.
        shape: The number of nodes along the depth and the lateral axes.

    Returns:
        A tuple of the sound speed and the density at each node, shaped ``shape``, in
        double precision.
    """
    depth = torch.arange(shape[0], dtype=torch.float64)[:, None]
    bottom = (
        half_space.top if half_space.interface is None else half_space.interface.bottom
    )
    in_bottom = (
        torch.zeros_like(depth, dtype=torch.bool)
        if half_space.interface is None
        else depth > half_space.interface.depth
    )

    def over_the_grid(top_value: float, bottom_value: float) -> Tensor:
        values = torch.tensor([top_value, bottom_value], dtype=torch.float64)
        return values[in_bottom.long()].expand(shape).contiguous()

    return (
        over_the_grid(half_space.top.sound_speed, bottom.sound_speed),
        over_the_grid(half_space.top.density, bottom.density),
    )


def sample_field(
    coordinates: Sequence[Tensor],
    t: float,
    *,
    case_id: str,
    gamma: float,
    **kwargs: object,
) -> dict[str, Tensor] | None:
    """
    Sample the exact acoustic field of a case on the mesh of a rollout.

    The function reads ``simulations/acoustic/<case_id>.yaml`` of the current project
    and solves the field there. Only the number of cells along each axis of
    ``coordinates`` sets the grid, and the node ``j`` sits at ``j``.

    Args:
        coordinates: The cell centres along each axis. The function supports two axes:
            the depth first, then the lateral axis.
        t: The physical time of the sample, in the case's time units. The solution runs
            ``round(t / dt)`` steps, at least one.
        case_id: The id of the case.
        gamma: The ratio of specific heats. The function ignores it.
        **kwargs: Extra keywords that the caller passes to every group. The function
            ignores them.

    Returns:
        A mapping with the ``density`` of the case, shaped ``(n_depth, n_lateral)`` and
        in the dtype of ``coordinates[0]``. It is ``None`` when the case is not covered.
    """
    del gamma, kwargs
    if len(coordinates) != 2:
        return None  # `solve` is a 2-D (depth, lateral) field
    path = Project.current().simulations / "acoustic" / f"{case_id}.yaml"
    if not path.is_file():
        return None
    case = yaml.safe_load(path.read_text())
    disc = case.get("discretization") or {}
    dx = float((disc.get("spatial") or {}).get("resolution", 1.0))
    dt = float((disc.get("temporal") or {}).get("resolution", 1.0))
    half_space = _medium(case, dx=dx, dt=dt)
    if half_space is None:
        return None
    emitters = _emitters(case, dx=dx, top=half_space.top)
    if not emitters:
        return None
    shape = (int(coordinates[0].numel()), int(coordinates[1].numel()))
    steps = max(1, round(t / dt))
    field = solve(
        half_space,
        emitters,
        shape=shape,
        dx=dx,
        dt=dt,
        steps=steps,
        frame_steps=[steps],
    )
    sound_speed, density0 = _medium_grid(half_space, shape=shape)
    density = density0 + field.wavefields[0] / sound_speed**2
    return {"density": density.to(dtype=coordinates[0].dtype)}
