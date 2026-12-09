# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The spatial derivative of the gradient calculators, and the lattice stencil of a grid.

The curl, divergence and gradient calculators of the macroscopic and porous families
import ``host_partials`` from this file. The solvers and the physics that difference by
the lattice stencil use :class:`LatticeStencil`. The file is separate from ``base.py``
because it imports the halo exchange and the lattice index tables, which the contract
does not need.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from neurde.calculators.base import CalculatorContext
from neurde.lattice import Lattice
from neurde.lattice.dd_indices import dd_plus_shift_indices
from neurde.lattice.link_indices import shifted_cell_indices
from neurde.runtime.distributed.halo import exchange_halo, exchange_halo_axis
from neurde.utils import differences
from neurde.utils.differences import Partials
from neurde.utils.layout import spatial_axis

if TYPE_CHECKING:
    from neurde.runtime.distributed.layout import DomainDecomposition

type Tensor = torch.Tensor


class SpatialDerivativeHost(ABC):
    """
    A calculator host that differentiates a field over its own grid.

    The LBM and a surrogate differentiate by the lattice stencil. The finite-volume
    solver differentiates by central differences. The calculators of curls, divergences
    and gradients take their derivatives from the host.
    """

    @abstractmethod
    def partials(self, field: Tensor) -> Partials:
        """
        Return the partial derivatives of a field along each axis.

        Args:
            field: The field, shape ``(B, C, *spatial)``.

        Returns:
            The partials as ``partial(i, j)``.
        """


def host_partials(solver: CalculatorContext, field: Tensor) -> Partials:
    """
    Return the partial derivatives of a field that the calculator host takes.

    Args:
        solver: The calculator host.
        field: The field, shape ``(B, C, *spatial)``.

    Returns:
        The partials as ``partial(i, j)``.

    Raises:
        TypeError: If the host does not differentiate over a grid, as a closure does
            not.
    """
    if not isinstance(solver, SpatialDerivativeHost):
        raise TypeError(f"{type(solver).__name__} has no grid to take derivatives over")
    return solver.partials(field)


class LatticeStencil:
    """
    The cells that the lattice stencil reads around each cell, and what it takes.

    The stencil is the isotropic lattice gradient ``(1 / theta) sum_i w_i c_i f(x + c_i)``
    (:func:`lattice_partial`). It is a property of the grid. The layout of the domain, the
    lattice and the axes that wrap decide which cells it reads. A solver builds one for
    its domain and differentiates with it. A physics that differences its observables is given
    that one.

    A periodic axis wraps. Past an open face of any kind the stencil reads the cell's own
    value again, the zero-gradient ghost of the stream. On the cells of a face layer a
    derivative is then one-sided, and half of the central one for a field with a gradient.
    The face condition does not change it. On an axis that a decomposition cuts the stencil
    reads the halo.

    A call can take the solid mask of the run, ``solid``. A read that crosses a wall then
    takes the mirror image about it (:func:`~neurde.utils.differences.mirrored`). Without a
    mask the stencil reads the cells of a wall as it reads any other. A calculator does not
    pass one. The mirror applies on a grid that is not decomposed, because it reads up to
    two cells across a wall.

    The stencil also gives the finite difference along one axis with given weights
    (:meth:`axis_derivative`), with the same reads.

    Args:
        layout: The domain decomposition of the run.
        lattice: The velocity set. Its links are the integer ones.
        periodic_axes: The spatial axes that wrap.

    Attributes:
        layout: The domain decomposition of the run.
        lattice: The velocity set.
        periodic_axes: The spatial axes that wrap.
    """

    def __init__(
        self,
        layout: DomainDecomposition,
        lattice: Lattice,
        periodic_axes: frozenset[int],
    ) -> None:
        self.layout = layout
        self.lattice = lattice
        self.periodic_axes = periodic_axes
        self.tables: dict[tuple[tuple[int, ...], torch.device], list[Tensor]] = {}
        self.walled: (
            tuple[tuple[tuple[int, ...], torch.device], Tensor, list[Tensor]] | None
        ) = None

    def read(
        self,
        field: Tensor,
        axis: int,
        offset: int,
        *,
        solid: Tensor | None = None,
        normal: bool = False,
        degree: int = 0,
    ) -> Tensor:
        """
        Return *field* at the cell ``x + offset e_axis`` for every cell ``x``.

        The read wraps on a periodic axis. Past an open face it takes the ghost of the
        given *degree*, where the default repeats the face cell
        (:func:`~neurde.utils.differences.displaced`). With a *solid* mask it mirrors at a
        wall (:func:`~neurde.utils.differences.mirrored`).

        Args:
            field: The field to read, shape ``(B, C, *spatial)``.
            axis: The spatial axis of the read.
            offset: The offset in cells. With a mask it is ``±1`` or ``±2``.
            solid: The solid mask of the grid, shape ``(*spatial)``, or ``None``.
            normal: Whether *field* is a component along *axis*, which is odd about a wall.
                Without a mask it has no effect.
            degree: The degree of the ghost past an open face. The value 0 repeats the face
                cell.

        Returns:
            The field at the offset cell, shape of ``field``.
        """
        wrap = axis in self.periodic_axes
        if solid is None:
            return differences.displaced(
                field, spatial_axis(axis), offset, wrap=wrap, degree=degree
            )
        return differences.mirrored(
            field, solid, axis, offset, wrap=wrap, normal=normal, degree=degree
        )

    def shift_indices(self, field: Tensor, solid: Tensor | None = None) -> list[Tensor]:
        """
        Return the cell that each link of each cell reads, one table for each axis.

        A decomposed grid takes them from the halo-padded tile. Otherwise they are built
        once for each grid and device. With a *solid* mask the tables follow :meth:`read`,
        one axis at a time along the link, so a diagonal read past the corner of a wall is
        a mirror of a mirror. They are kept for that mask, the last one that came.

        Args:
            field: A field of shape ``(B, C, *spatial)``. Its grid and device select the
                tables.
            solid: The solid mask of the grid, shape ``(*spatial)``, or ``None``.

        Returns:
            One table of shape ``(Q, *spatial)`` for each axis.

        Raises:
            NotImplementedError: If the grid is decomposed and there is a mask.
        """
        links = self.lattice.integer_links
        if self.layout.enabled:
            if solid is not None:
                raise NotImplementedError(
                    "a wall mirror reads up to two cells across a wall: it needs a grid "
                    "that is not decomposed"
                )
            return dd_plus_shift_indices(
                self.layout,
                lattice_units=links,
                device=field.device,
                periodic_axes=self.periodic_axes,
            )
        key = (tuple(field.shape[2:]), field.device)
        if solid is None:
            if key not in self.tables:
                plus = shifted_cell_indices(
                    key[0],
                    links.to(device=field.device),
                    sign=1,
                    periodic_axes=self.periodic_axes,
                )
                self.tables[key] = [table[0] for table in plus]
            return self.tables[key]
        if (
            self.walled is not None
            and self.walled[0] == key
            and self.walled[1] is solid
        ):
            return self.walled[2]
        axes = [
            torch.arange(n, device=field.device, dtype=torch.float64) for n in key[0]
        ]
        coordinates = torch.stack(torch.meshgrid(*axes, indexing="ij"))[None]
        cells = []
        for link in links.tolist():
            moved = coordinates
            for axis, step in enumerate(link):
                if step:
                    moved = self.read(moved, axis, step, solid=solid)
            cells.append(moved[0])
        reached = torch.stack(cells).round().long()
        tables = [reached[:, axis] for axis in range(len(key[0]))]
        self.walled = (key, solid, tables)
        return tables

    def partials(self, field: Tensor, solid: Tensor | None = None) -> Partials:
        """
        Return the partial derivatives of a vector field, with its halo exchanged.

        Args:
            field: The field, shape ``(B, D, *spatial)``.
            solid: The solid mask of the grid, shape ``(*spatial)``, or ``None``.

        Returns:
            The partials as ``partial(i, j)``, each of shape ``(B, 1, *spatial)``.
        """
        if self.layout.enabled:
            field = exchange_halo(field, self.layout)
        return shifted_partials(field, self.lattice, self.shift_indices(field, solid))

    def gradient(self, field: Tensor, solid: Tensor | None = None) -> Tensor:
        """
        Return the gradient of a scalar field.

        Args:
            field: The field, shape ``(B, 1, *spatial)``.
            solid: The solid mask of the grid, shape ``(*spatial)``, or ``None``.

        Returns:
            The gradient, shape ``(B, D, *spatial)``.
        """
        partial = self.partials(field, solid)
        return torch.cat([partial(axis, 0) for axis in range(self.lattice.D)], dim=1)

    def divergence(self, field: Tensor, solid: Tensor | None = None) -> Tensor:
        """
        Return the divergence of a vector field.

        Args:
            field: The field, shape ``(B, D, *spatial)``.
            solid: The solid mask of the grid, shape ``(*spatial)``, or ``None``.

        Returns:
            The divergence, shape ``(B, 1, *spatial)``.
        """
        partial = self.partials(field, solid)
        return torch.stack([partial(axis, axis) for axis in range(self.lattice.D)]).sum(
            dim=0
        )

    def neighbours(
        self, field: Tensor, axis: int, *, solid: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """
        Return the cells before and after each cell of *field* along *axis*.

        A periodic axis wraps. An open axis repeats its edge cell past the face. On an axis
        that a decomposition cuts, the cell of the neighbouring tile is the halo. With a
        *solid* mask, a cell of a wall is replaced by the cell that reads it, the mirror
        image of a wall one cell away. The mask crosses a tile as an extra channel.

        Args:
            field: A field of shape ``(B, C, *spatial)``.
            axis: The spatial axis, counted from 0 for the first spatial axis.
            solid: The solid mask of the grid, shape ``(*spatial)``, or ``None``.

        Returns:
            The cells before and the cells after each cell. Each has the shape of ``field``.
        """
        dim = spatial_axis(axis)
        layout = self.layout
        halo = layout.halo_widths[axis] if layout.enabled else 0
        if halo > 0 and axis in layout.sharded_axes:
            channels = field.shape[1]
            size = field.shape[dim]
            if solid is not None:
                mask = solid.to(field).expand(field.shape[0], 1, *field.shape[2:])
                field_and_mask = torch.cat((field, mask), dim=1)
            else:
                field_and_mask = field
            padded = exchange_halo_axis(field_and_mask, layout, axis)
            before = padded.narrow(dim, halo - 1, size)
            after = padded.narrow(dim, halo + 1, size)
            if solid is None:
                return before, after
            return (
                torch.where(before[:, channels:] > 0.5, field, before[:, :channels]),
                torch.where(after[:, channels:] > 0.5, field, after[:, :channels]),
            )
        return (
            self.read(field, axis, -1, solid=solid),
            self.read(field, axis, 1, solid=solid),
        )

    def axis_derivative(
        self,
        field: Tensor,
        axis: int,
        *,
        weights: Sequence[float] = differences.CENTRAL_WEIGHTS,
        degree: int = 1,
        solid: Tensor | None = None,
        normal: bool = False,
    ) -> Tensor:
        """
        Return ``d field / d x_axis`` by a central difference with the given *weights*.

        The reads are those of :meth:`read`. The caller builds the weights once
        (:func:`~neurde.utils.differences.derivative_weights`), so that a compiled step does
        not trace their construction. The cells are one apart, as the lattice step is.

        Args:
            field: A field of shape ``(B, C, *spatial)``.
            axis: The spatial axis of the derivative.
            weights: The weights ``a_1, ..., a_m`` of the difference, nearest cell first.
            degree: The degree of the ghost past an open face.
            solid: The solid mask of the grid, shape ``(*spatial)``, or ``None``.
            normal: Whether *field* is a component along *axis*, which is odd about a wall.

        Returns:
            The derivative, same shape as *field*.

        Raises:
            NotImplementedError: If a decomposition cuts *axis*. The halo has a width for
                the nearest cell only.
        """
        if self.layout.enabled and axis in self.layout.sharded_axes:
            raise NotImplementedError(
                f"the axis {axis} is cut by a decomposition, and a difference of "
                f"{2 * len(weights) + 1} points reads past the halo of the nearest cell"
            )

        if solid is None:
            return differences.finite_difference(
                field,
                axis,
                wrap=axis in self.periodic_axes,
                weights=weights,
                degree=degree,
            )

        def read(shifted: Tensor, offset: int) -> Tensor:
            return self.read(
                shifted, axis, offset, solid=solid, normal=normal, degree=degree
            )

        return differences.weighted_difference(field, weights, read)

    def diagonal_derivative(
        self,
        vector: Tensor,
        *,
        weights: Sequence[float] = differences.CENTRAL_WEIGHTS,
        degree: int = 1,
        solid: Tensor | None = None,
    ) -> Tensor:
        """
        Return ``∂_a v_a`` for each axis ``a``, with no sum, by :meth:`axis_derivative`.

        A component is read along its own axis, so it is odd about a wall.

        Args:
            vector: The vector field, shape ``(B, D, *spatial)``.
            weights: The weights ``a_1, ..., a_m`` of the difference, nearest cell first.
            degree: The degree of the ghost past an open face.
            solid: The solid mask of the grid, shape ``(*spatial)``, or ``None``.

        Returns:
            The derivatives, shape ``(B, D, *spatial)``.
        """
        return torch.cat(
            [
                self.axis_derivative(
                    vector[:, a : a + 1],
                    a,
                    weights=weights,
                    degree=degree,
                    solid=solid,
                    normal=True,
                )
                for a in range(self.lattice.D)
            ],
            dim=1,
        )


def lattice_partial(
    u: Tensor,
    i: int,
    j: int,
    weighted_lattice: Tensor,
    shift_indices: Sequence[Tensor],
    quadrature_temperature: Tensor,
) -> Tensor:
    """
    Compute the lattice-stencil partial derivative ``J[i, j] = ∂u_j / ∂x_i``.

    The operator is the isotropic lattice gradient::

        grad psi = (1/T) sum_i w_i c_i psi(r + c_i) + O(grad^3),

    where ``T`` is defined by the second moment of the weights,
    ``sum_i w_i c_ia c_ib = T d_ab``. See [@Ramadugu2013, Eqs. 2, 9 and 11] (curl).
    ``T`` is "a lattice-dependent constant", and ``T = 1/3`` on D2Q9.
    [@DeRosis2021, Eq. 56] uses the same construction with static D2Q9 weights and the lattice constant in
    the divisor.

    The stencil is anchored at the lattice reference temperature ``theta_0``. The
    weights and the divisor are both evaluated there. The divisor is then exactly the
    second moment of the weights, which is the defining invariant of the operator. This
    is numerics and not thermodynamics. The derivative of a macroscopic field is a
    kinematic quantity. The local temperature of a compressible flow must not enter
    here.

    The curl and divergence calculators of a vector field share this function.

    Args:
        u: The vector field, shape ``(B, D, *spatial)``.
        i: The axis of the derivative, a lattice axis.
        j: The component of the field to differentiate.
        weighted_lattice: ``lattice_weights.unsqueeze(2) * lattice.view(...)``, shape
            ``(1, Q, D, *ones)``.
        shift_indices: One index table for each spatial axis, shape ``(Q, *spatial)``.
            The tables give the cells that the ``Q`` links read.
        quadrature_temperature: The lattice constant ``theta_0`` that the weights were
            built at (``lattice.reference_temperature``). The sum is divided by it. It
            is not the flow temperature and not ``gamma R T``.

    Returns:
        The partial derivative, shape ``(B, 1, *spatial)``.
    """
    return (
        torch.sum(
            u[:, j, *shift_indices] * weighted_lattice[:, :, i],
            dim=1,
            keepdim=True,
        )
        / quadrature_temperature
    )


def shifted_partials(
    field: Tensor, lattice: Lattice, shift_indices: Sequence[Tensor]
) -> Partials:
    """
    Return ``partial(i, j) = ∂_i field_j`` of a vector field by the lattice stencil.

    The stencil is :func:`lattice_partial` over the cells that ``shift_indices`` read.
    The links are the integer ones that the cells are gathered along
    (``grad_abscissae``). They are not the shifted velocities, because a global shift
    ``s`` in the weights' links would add ``s psi / theta_0`` to every partial.

    Args:
        field: The vector field, shape ``(B, D, *spatial)``.
        lattice: The velocity set.
        shift_indices: One index table for each spatial axis, shape ``(Q, *spatial)``.

    Returns:
        The partials as ``partial(i, j)``, each of shape ``(B, 1, *spatial)``.
    """
    n_dims = len(field.shape) - 2
    links = lattice.grad_abscissae
    # The operator is anchored at theta_0 (:func:`lattice_partial`), so its weights are a
    # constant set, not a field: they are taken at a singleton temperature and broadcast
    # against any ``(B, ..., *spatial)`` operand.
    quadrature_temperature = field.new_tensor(lattice.reference_temperature)
    weights = lattice.weights(quadrature_temperature.reshape((1,) * field.ndim))
    weighted_lattice = weights.unsqueeze(2) * links.view(
        [1, links.shape[0], n_dims] + [1] * n_dims
    )

    def partial(i: int, j: int) -> Tensor:
        return lattice_partial(
            field, i, j, weighted_lattice, shift_indices, quadrature_temperature
        )

    return partial
