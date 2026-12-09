# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The acoustic medium laid on the grid, as the density, the link length and the viscosity.

A case authors parallel layers (:class:`~neurde.config.physics.acoustic.AcousticMedium`)
or a field read from files
(:class:`~neurde.physics_schemes.acoustic.parameters.AcousticFieldMedium`). The physics
needs the density, the link length and the viscosity of the node that each cell is. The
layers lie along one axis. Each layer is a profile over that axis, held as a
broadcastable view over the grid. A field is one value per cell, in any dimension.

A *region* is a run of cells in which the medium varies smoothly. A new region begins
where the density or the sound speed jumps between two layers. That jump is an interface.
A layer that ramps does not begin a region. A viscosity that changes does not either.

``Acoustic`` physics in ``physics.py`` and the context builders of the tests import this
file. It is separate from the physics class so that the layout of the medium can be built
and tested on its own. ``field.py`` reads the files, and this file lays out what it reads.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from neurde.constants import LINK_SCALE_INTEGER_TOLERANCE, MEDIUM_CONTINUITY_TOLERANCE
from neurde.grid.link_frame import UNIT_LINKS, LinkFrame
from neurde.grid.medium_links import MediumLinks
from neurde.physics_schemes.acoustic.field import medium_field
from neurde.utils.layout import spatial_axis

if TYPE_CHECKING:
    from torch import Tensor

    from neurde.context.context import NeurdeContext
    from neurde.physics_schemes.acoustic.parameters import AcousticPhysicsParameters


@dataclass(frozen=True, slots=True)
class MediumGrid:
    """
    What each cell of the medium is, in the solver's units.

    Every field has shape ``(1, 1, *local_grid)``. In a layered medium, each field is an
    expanded view of a profile along the layering axis. It costs no memory beyond the
    layers.

    Args:
        density: The rest density ρ₀(x).
        links: The links of the cells that this medium lays out. They hold
            ``n(x) = c(x) / c_s``, which is the sound speed in lattice sound speeds, and
            the regions between the interfaces. The stream moves the population of each
            cell by it.
        kinematic_viscosity: The viscosity ν(x). It is the ambient viscosity where a layer
            states none.
        axis: The axis that the layers lie along. ``None`` means that the medium is no
            layers and has no interface. Where ``dip`` is 0, the axis is the normal of
            every interface.
        dip: The angle in degrees that the interfaces make with the other axis.
    """

    density: Tensor
    links: MediumLinks
    kinematic_viscosity: Tensor
    axis: int | None = None
    dip: float = 0.0

    @property
    def parallel(self) -> bool:
        """Whether the interfaces are planes across one axis, not a staircase."""
        return self.axis is not None and self.dip == 0.0

    def profile(self, field: Tensor) -> Tensor:
        """
        Take a field along the layering axis.

        Args:
            field: A field over the grid, of shape ``(1, 1, *grid)``. The medium must have
                parallel interfaces.

        Returns:
            The profile of the field, of shape ``(length,)``.
        """
        assert self.parallel and self.axis is not None
        return (
            field[0, 0]
            .movedim(self.axis, 0)
            .reshape(field.shape[spatial_axis(self.axis)], -1)[:, 0]
        )

    @property
    def has_gradients(self) -> bool:
        """
        Whether the sound speed or the density varies inside a region.

        The medium varies inside a region when neighbours along any axis differ by more than
        ``MEDIUM_CONTINUITY_TOLERANCE``. ``MediumGrid.rasterize`` draws such a line between
        one medium and a contrast.
        """
        region = self.links.region
        for axis in range(2, region.dim()):
            ahead = [slice(None)] * region.dim()
            behind = list(ahead)
            ahead[axis], behind[axis] = slice(1, None), slice(None, -1)
            same = region[tuple(ahead)] == region[tuple(behind)]
            steady = torch.ones_like(same)
            for field in (self.density, self.links.scale):
                steady &= torch.isclose(
                    field.expand(region.shape)[tuple(ahead)],
                    field.expand(region.shape)[tuple(behind)],
                    rtol=MEDIUM_CONTINUITY_TOLERANCE,
                    atol=0.0,
                )
            if bool((same & ~steady).any()):
                return True
        return False

    @classmethod
    def rasterize(
        cls,
        parameters: AcousticPhysicsParameters,
        context: NeurdeContext,
    ) -> MediumGrid | None:
        """
        Lay out the medium of the parameters on the grid of this rank.

        A field (``AcousticFieldMedium``) is one smooth region. Its viscosity gives every
        cell the ``tau`` of the recipe, ``nu = (tau - 1/2) theta_0 n^2``, so that
        ``nu / n^2`` is the same everywhere. The rest of this text is about the layers.

        A node belongs to the layer that holds its coordinate along the axis. The nodes
        before the first interface are the first layer. A node on an interface is in the
        layer below it, as in :class:`~neurde.reference.acoustic.layered.Interface`. The
        ``grid.link_frame`` of the context is the run's frame, from ``medium_link_frame``.
        The links of this medium have its scale.

        Where one layer ends at the density and the sound speed that the next starts at, to
        ``MEDIUM_CONTINUITY_TOLERANCE``, the two layers are one region. A jump in either
        begins a new region. An interface lies between regions. A ramp does not begin one,
        and a viscosity that changes does not either.

        Args:
            parameters: The acoustic physics parameters.
            context: The context of the run. It supplies the grid, the layout and the
                geometry.

        Returns:
            The medium, or ``None`` for a uniform medium.
        """
        if parameters.field_density_asset is not None:
            return cls.of_field(parameters, context)
        layers = LayerGrid.of(parameters, context)
        density = parameters.layer_density
        viscosity = parameters.layer_kinematic_viscosity
        density_end = parameters.layer_density_end
        sound_speed = parameters.layer_fluid_sound_speed
        sound_speed_end = parameters.layer_fluid_sound_speed_end
        if (
            layers is None
            or density is None
            or viscosity is None
            or density_end is None
            or sound_speed is None
            or sound_speed_end is None
        ):
            return None
        scale = context.grid.link_frame.scale
        assert scale is not None
        jumps = ~(
            torch.isclose(
                density_end[:-1],
                density[1:],
                rtol=MEDIUM_CONTINUITY_TOLERANCE,
                atol=0.0,
            )
            & torch.isclose(
                sound_speed_end[:-1],
                sound_speed[1:],
                rtol=MEDIUM_CONTINUITY_TOLERANCE,
                atol=0.0,
            )
        )
        regions = torch.cat(
            [jumps.new_zeros(1, dtype=torch.long), torch.cumsum(jumps.long(), 0)]
        )
        return cls(
            density=layers.over_the_grid(density, density_end),
            links=MediumLinks(
                scale=scale,
                region=regions[layers.layer]
                .reshape(layers.shape)
                .expand(1, 1, *layers.grid),
                midpoint_degree=parameters.link_scale_degree,
            ),
            kinematic_viscosity=layers.over_the_grid(viscosity),
            axis=layers.axis,
            dip=parameters.medium_dip,
        )

    @classmethod
    def of_field(
        cls,
        parameters: AcousticPhysicsParameters,
        context: NeurdeContext,
    ) -> MediumGrid:
        """
        Lay out the field medium of the parameters on the grid.

        The field is one region. Its ``n`` is the one of the ``link_frame`` of the grid.

        Args:
            parameters: The acoustic physics parameters. They must state a field recipe.
            context: The context of the run.

        Returns:
            The medium.

        Raises:
            NotImplementedError: If the grid of this rank is not the whole grid, because
                domain decomposition is not supported for a field.
        """
        tau = parameters.field_time_scale
        scale = context.grid.link_frame.scale
        assert tau is not None and scale is not None
        grid = context.layout.local_grid
        if grid != context.grid.counts:
            raise NotImplementedError(
                "acoustic medium field: a rank would need the field's window of its own "
                "cells; domain decomposition is not supported"
            )
        density, _ = medium_field(
            parameters, grid, context.assets, dtype=scale.dtype, device=scale.device
        )
        return cls(
            density=density,
            links=MediumLinks(
                scale=scale,
                region=torch.zeros(scale.shape, dtype=torch.long, device=scale.device),
                midpoint_degree=parameters.link_scale_degree,
            ),
            kinematic_viscosity=(tau - 0.5) * parameters.temperature * scale**2,
        )


@dataclass(frozen=True, slots=True)
class LayerGrid:
    """
    Where each cell of the grid of this rank lies in the layers of a medium.

    Args:
        axis: The axis that the layers lie along.
        layer: The index of the layer of each position along the axis, as integers of
            shape ``(length,)``. Where the interfaces are tilted, it is the layer of each
            cell, over the grid.
        along: How far along its layer each position is, in ``[0, 1]``. The shape is
            ``(length,)``, or the grid where the interfaces are tilted. A layer ramps from
            its first interface to its last. The two outer layers have only one
            interface.
        shape: The shape that broadcasts a profile. It is ``(1, 1, ...)`` with the length
            of the grid on the axis. Where the interfaces are tilted, it is the shape of
            the grid.
        grid: The number of cells along each axis of the grid of this rank.
    """

    axis: int
    layer: Tensor
    along: Tensor
    shape: tuple[int, ...]
    grid: tuple[int, ...]

    @classmethod
    def of(
        cls, parameters: AcousticPhysicsParameters, context: NeurdeContext
    ) -> LayerGrid | None:
        """
        Find the layers of the parameters on the grid.

        An interface is a case length over the length of a cell. An interface that is
        authored on a node therefore arrives a rounding error off it. For example
        ``3 * 0.1 / 0.1`` is 3.0000000000000004. Within ``LINK_SCALE_INTEGER_TOLERANCE``
        of a cell of a node, the interface is on the node, which is below it. Where the
        interfaces are tilted (``AcousticMedium.dip``), the position of a cell is
        ``x_axis + tan(dip) x_other``, and a node on a line is below it.

        Args:
            parameters: The acoustic physics parameters.
            context: The context of the run.

        Returns:
            The layers, or ``None`` for a uniform medium.
        """
        axis = parameters.medium_axis
        interfaces = parameters.interfaces
        if axis is None or interfaces is None:
            return None
        nearest = interfaces.round()
        interfaces = torch.where(
            (interfaces - nearest).abs() <= LINK_SCALE_INTEGER_TOLERANCE,
            nearest,
            interfaces,
        )
        grid = tuple(context.layout.local_grid)
        coordinate, _ = context.geometry.axis_global_coordinates(
            axis, grid[axis], device=interfaces.device, dtype=interfaces.dtype
        )
        shape = [1] * (2 + len(grid))
        shape[spatial_axis(axis)] = grid[axis]
        if parameters.medium_dip != 0.0:
            other = 1 - axis
            lateral, _ = context.geometry.axis_global_coordinates(
                other, grid[other], device=interfaces.device, dtype=interfaces.dtype
            )
            across = [1] * len(grid)
            across[other] = grid[other]
            coordinate = coordinate.reshape(shape[2:]) + math.tan(
                math.radians(parameters.medium_dip)
            ) * lateral.reshape(across)
            shape = [1, 1, *grid]
        layer = torch.bucketize(coordinate, interfaces, right=True)
        infinity = torch.tensor(
            [torch.inf], dtype=interfaces.dtype, device=interfaces.device
        )
        lower = torch.cat([-infinity, interfaces])[layer]
        width = torch.cat([interfaces, infinity])[layer] - lower
        along = torch.where(
            torch.isfinite(width),
            ((coordinate - lower) / width).clamp(0.0, 1.0),
            torch.zeros_like(coordinate),
        )
        return cls(axis=axis, layer=layer, along=along, shape=tuple(shape), grid=grid)

    def over_the_grid(self, start: Tensor, end: Tensor | None = None) -> Tensor:
        """
        Spread a per-layer value over the grid.

        Args:
            start: The value at the start of each layer, of shape ``(L,)``.
            end: The value at the end of each layer, of shape ``(L,)``. If it is given, the
                value ramps from ``start`` to ``end`` along the layer. ``None`` means no
                ramp.

        Returns:
            The value of each cell, of shape ``(1, 1, *grid)``.
        """
        value = start[self.layer]
        if end is not None:
            value = value + (end[self.layer] - start[self.layer]) * self.along
        return value.reshape(self.shape).expand(1, 1, *self.grid)


def medium_link_frame(
    parameters: AcousticPhysicsParameters, context: NeurdeContext
) -> LinkFrame:
    """
    Compute ``n(x) = c(x) / c_s`` of the medium on the grid, in the units of the solver.

    The lattice has its own links for a uniform medium.

    Args:
        parameters: The acoustic physics parameters.
        context: The context of the run.

    Returns:
        The link frame of the run. It is ``UNIT_LINKS`` for a uniform medium.
    """
    if parameters.field_density_asset is not None:
        density, sound_speed = medium_field(
            parameters,
            context.layout.local_grid,
            context.assets,
            dtype=parameters.temperature.dtype,
            device=parameters.temperature.device,
        )
        del density
        return LinkFrame(sound_speed / parameters.fluid_sound_speed)
    layers = LayerGrid.of(parameters, context)
    sound_speed = parameters.layer_fluid_sound_speed
    sound_speed_end = parameters.layer_fluid_sound_speed_end
    if layers is None or sound_speed is None or sound_speed_end is None:
        return UNIT_LINKS
    lattice_speed = parameters.fluid_sound_speed
    return LinkFrame(
        layers.over_the_grid(
            sound_speed / lattice_speed, sound_speed_end / lattice_speed
        )
    )
