# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The solid cells that a run holds at a fixed equilibrium, and their helpers.

``FixedEquilibriumRegion`` overwrites its cells with a prescribed macroscopic state and
the matching equilibrium populations. ``resolve_fixed_region_observables`` finds that state,
and ``velocity_write_tensor`` shapes the velocity for the write.

The LBM wall manager and the IBM blanked interior share the region, and
``neurde.ibm.recording`` and ``neurde.obstacles.immersed`` also import it. The file is
separate because it sits in ``neurde.ibm``, which cannot import the LBM solver.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any, ClassVar

import torch
from torch import Tensor

from neurde.config.common.walls import WallConditionConfig
from neurde.fields import Fields
from neurde.io.rollout.geometry_metadata import BoundaryDisplayStyle
from neurde.utils.cell_set import CellSet, write_masked_cells

if TYPE_CHECKING:
    from neurde.equilibrium_closures.base_equilibrium import BaseEquilibrium
    from neurde.normalization.normalize import Normalize
    from neurde.solver.base import BaseSolver

VelocitySpec = float | Sequence[float] | Tensor


@dataclass
class FixedEquilibriumRegion:
    """
    A set of solid cells that the run overwrites with a fixed state and its equilibrium.

    After streaming, ``apply`` overwrites every selected cell with the fixed
    ``(ρ, u, T)`` and the matching equilibrium populations. Used alone as
    ``type: fixed_equilibrium``, the region is the cylinder or acoustic reservoir. It is
    **not** a physical wall boundary condition. It can also sanitize a ``solid_wall``
    interior after the physical link condition has consumed the streamed outgoing
    populations.

    The stored ``density``, ``temperature`` and ``velocity`` are physical values from
    YAML or from the ``parameters`` initial condition. Pass ``solver`` to ``apply`` to
    map them into the active lattice frame under lattice or batch normalization.

    Prefer
    :class:`~neurde.solver.lbm.boundaries.walls.conditions.momentum.StationaryNoSlip`
    with :class:`~neurde.solver.lbm.boundaries.walls.conditions.thermal.IsothermalWall`
    for obstacle solids.

    ``DISPLAY.fill_interior`` is true, so the cell maps hatch the inactive volumes.
    A permeable interior (``interior: active`` on ``solid_wall``) omits the volume
    layer.

    Args:
        mask: Boolean mask of the cells of the region on the spatial grid.
        device: The device that the values of the region move to when ``apply`` has no
            solver.
        dtype: The dtype that the values of the region take when ``apply`` has no
            solver.
        mass_observable: The name of the mass observable of the physics. The density of the region
            is its value.
        energy: The label of the energy population of the physics. ``None`` for a physics
            with none, whose temperature is one scalar and not a field.
        density: The physical density, a value of the mass observable. ``None`` leaves
            the mass of the cells as it is.
        temperature: The physical temperature. ``None`` leaves the temperature as it is.
            The region writes it only when the physics has an energy population.
        velocity: The physical velocity. A float fills every component. A sequence has
            one component or ``D``. A tensor is an Eulerian field of shape
            ``(D, *spatial)`` or ``(B, D, *spatial)``, for example the blanked ``ω×r``.
    """

    DISPLAY: ClassVar[BoundaryDisplayStyle] = BoundaryDisplayStyle(
        key="fixed_equilibrium",
        label="fixed eq. interior",
        color="#B279A2",
        hatch="..",
        fill_interior=True,
    )

    mask: torch.Tensor
    device: torch.device
    dtype: torch.dtype
    mass_observable: str
    energy: str | None
    density: float | Tensor | None = None
    temperature: float | Tensor | None = None
    velocity: VelocitySpec = 0.0

    @cached_property
    def numbers(self) -> dict[str, float | tuple[float, ...]]:
        """
        The observables that the region sets to numbers of its own.

        An observable that is a field or ``None`` is not in the mapping. The equilibrium on
        the region stays the same while these numbers stay the same. The property reads
        the numbers once, because reading a number that the device holds forces a sync.
        """
        found: dict[str, float | tuple[float, ...]] = {}
        for name, value in (
            (self.mass_observable, self.density),
            ("temperature", self.temperature),
            ("velocity", self.velocity),
        ):
            if isinstance(value, Tensor):
                if value.ndim > 0:
                    continue
                value = float(value)
            if value is None:
                continue
            found[name] = (
                tuple(float(v) for v in value) if isinstance(value, Sequence) else value
            )
        return found

    @cached_property
    def cells(self) -> CellSet:
        """The cells of the region, found once because the mask does not change."""
        return CellSet.from_mask(self.mask)

    def apply(
        self,
        fields: Fields,
        *,
        equilibrium_for: Callable[[str], BaseEquilibrium[Any]],
        dist_labels: tuple[str, ...],
        solver: Normalize | None = None,
    ) -> Fields:
        """
        Overwrite the cells of the region with the fixed state and its equilibrium.

        The method writes the velocity, the temperature and the mass observable
        (``mass``) on the cells. It then solves the equilibrium of each population on those cells alone and writes
        it to the populations.

        Args:
            fields: The fields of the step. The method updates the observables and the
                populations in place.
            equilibrium_for: The function that returns the equilibrium closure of a
                population label.
            dist_labels: The labels of the populations to overwrite. A label that is not
                in ``fields.dists`` is skipped.
            solver: The normalization that maps the physical values into the lattice
                frame. ``None`` uses them as they are, on the device and in the dtype of
                the region.

        Returns:
            ``fields``, the same object. It is returned unchanged when the region has no
            cells.
        """
        mask = self.mask
        if self.cells.index.numel() == 0:
            return fields

        observables = fields.observables

        def _observable(key: str, value: float | Tensor) -> float | Tensor:
            if solver is None:
                if isinstance(value, Tensor):
                    return value.to(device=self.device, dtype=self.dtype)
                return value
            return solver.scalar_to(key, value)

        obs = dict(observables)
        if "velocity" in obs:
            u_field = obs["velocity"]
            u_write = velocity_write_tensor(
                self.velocity,
                field=u_field,
                normalize_component=lambda v: _observable("velocity", v),
            )
            obs["velocity"] = write_masked_cells(u_field, mask, u_write)
        # An isothermal physics carries one scalar temperature, not a field.
        if (
            self.temperature is not None
            and "temperature" in obs
            and self.energy is not None
            and self.energy in fields.dists
        ):
            obs["temperature"] = write_masked_cells(
                obs["temperature"],
                mask,
                _observable("temperature", self.temperature),
            )
        if self.density is not None and self.mass_observable in obs:
            obs[self.mass_observable] = write_masked_cells(
                obs[self.mass_observable],
                mask,
                _observable(self.mass_observable, self.density),
            )

        dists = fields.dists
        for label in dist_labels:
            if label not in dists:
                continue
            # Solved on this region's cells alone: they are a handful of the grid's.
            eq = equilibrium_for(label).at_cells(
                obs,
                self.cells,
                like=fields,
                given=self.numbers,
                key=tuple(self.numbers.values()),
                context="FixedEquilibriumRegion",
            )
            dists[label] = self.cells.write(dists[label], eq)
        observables.clear()
        observables.update(obs)
        return fields


def velocity_write_tensor(
    velocity: VelocitySpec,
    *,
    field: Tensor,
    normalize_component: Callable[[Any], Tensor | float],
) -> Tensor:
    """
    Build a broadcastable velocity tensor for ``write_masked_cells``.

    A uniform specification gives shape ``(1, D, *spatial_ones)``. An Eulerian field
    gives shape ``(B, D, *spatial)`` that matches ``field``. A field with batch size 1
    expands to the batch of ``field``.

    Args:
        velocity: A float, a sequence or a tensor. A float fills every component. A
            sequence or a tensor of rank below 2 has 1 or ``D`` elements. A tensor of
            shape ``(D, *spatial)`` or ``(B, D, *spatial)`` is an Eulerian field.
        field: The velocity observable of shape ``(B, D, *spatial)``. It gives ``D``,
            the device and the dtype.
        normalize_component: The function that maps one physical velocity component into
            the lattice frame. An Eulerian field takes its scale from
            ``normalize_component(1.0)``.

    Returns:
        The velocity tensor in the dtype of ``field``.

    Raises:
        ValueError: If ``field`` has fewer than 2 dimensions, if an Eulerian field does
            not match ``field``, or if a uniform velocity has a length other than 1 or
            ``D``.
    """
    if field.ndim < 2:
        raise ValueError(
            f"velocity field must be (B, D, *spatial), got shape {tuple(field.shape)}"
        )
    dim = field.shape[1]
    spatial_rank = field.ndim - 2
    device, dtype = field.device, field.dtype
    spatial = tuple(field.shape[2:])

    if isinstance(velocity, Tensor) and velocity.ndim >= 2:
        v = velocity.detach().to(device=device, dtype=dtype)
        if v.ndim == spatial_rank + 1 and v.shape[0] == dim:
            v = v.unsqueeze(0)
        if v.ndim != field.ndim or v.shape[1] != dim or tuple(v.shape[2:]) != spatial:
            raise ValueError(
                f"velocity field shape {tuple(velocity.shape)} incompatible with "
                f"observables velocity {tuple(field.shape)}"
            )
        scale = normalize_component(1.0)
        v = v * (scale.reshape(()) if isinstance(scale, Tensor) else scale)
        if v.shape[0] == 1 and field.shape[0] > 1:
            v = v.expand(field.shape[0], *v.shape[1:])
        return v

    if isinstance(velocity, (float, int)):
        comps = [velocity] * dim
    elif isinstance(velocity, Tensor):
        flat = velocity.detach().to(device=device, dtype=dtype).reshape(-1)
        if flat.numel() == 1:
            comps = [flat[0]] * dim
        elif flat.numel() == dim:
            comps = list(flat.unbind())
        else:
            raise ValueError(
                f"velocity tensor length {flat.numel()} must be 1 or D={dim}"
            )
    else:
        comps = list(velocity)
        if len(comps) == 1:
            comps = comps * dim
        elif len(comps) != dim:
            raise ValueError(f"velocity length {len(comps)} must be 1 or D={dim}")

    parts = [normalize_component(c) for c in comps]
    scalars: list[Tensor] = []
    for p in parts:
        if isinstance(p, Tensor):
            scalars.append(p.reshape(()).to(device=device, dtype=dtype))
        else:
            scalars.append(torch.as_tensor(p, device=device, dtype=dtype))
    vec = torch.stack(scalars, dim=0)
    return vec.view(1, dim, *([1] * spatial_rank))


def resolve_fixed_region_observables(
    solver: BaseSolver, spec: WallConditionConfig, *, mass_observable: str
) -> tuple[float | Tensor | None, float | Tensor | None, VelocitySpec]:
    """
    Resolve the density, temperature and velocity of a fixed-equilibrium region.

    All three are physical values. Density and temperature each take the first value
    that exists in this order. The first is the obstacle ``spec``, where ``None`` means
    unset. The second is the case initial conditions. The third is the reference state
    of the physics, which is the freestream or reservoir that the equations expand
    about. The velocity comes from ``spec`` alone, and is 0 when ``spec`` leaves it
    unset.

    The density is the observable that the physics conserves. A shallow-water region
    holds a height.

    Args:
        solver: The solver. It gives the initial conditions and the case physics
            parameters.
        spec: The wall condition of the obstacle.
        mass_observable: The observable that the physics conserves. The ``density`` of the region
            is this observable.

    Returns:
        A tuple of density, temperature and velocity. The density and the temperature
        are ``None`` when no source sets them. The velocity is a list, a tensor or a
        float.
    """
    ic = solver.context.initial_conditions
    parameters = solver.context.physics_parameters.case

    def _first[T](*values: T | None) -> T | None:
        for value in values:
            if value is not None:
                return value
        return None

    density = _first(
        spec.density,
        ic.get(mass_observable),
        parameters.tensor_by_name(mass_observable),
    )
    temperature = _first(
        spec.temperature,
        ic.get("temperature"),
        parameters.reference_temperature,
    )
    raw = spec.velocity if spec.velocity is not None else 0.0
    velocity: VelocitySpec = list(raw) if isinstance(raw, list) else raw
    return density, temperature, velocity
