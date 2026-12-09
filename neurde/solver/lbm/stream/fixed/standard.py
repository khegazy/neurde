# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The pull-streaming module of the lattice Boltzmann step.

This file holds ``StandardStream``, which moves each collided population along its link.
It pulls from the neighbouring cell. Where a lattice shift or a link scale gives a
fractional displacement, it pulls by interpolation. Under domain decomposition it reads
halo-padded tables. The file also holds ``StreamTap`` and ``LinkPull``, the pulls it
builds.

The domain faces and the physics import this file, and the solver builds the stream
through ``get_stream`` in ``stream/__init__``. ``VectorStream``, the gather helpers and
the interpolation kernels sit in their own files, so the scalar stream carries no vector
bookkeeping.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import nn

from neurde.config.components.solver import LBMSolverConfig
from neurde.constants import CUT_STENCIL_DEGREE
from neurde.context.numeric import Numeric
from neurde.fields import Fields
from neurde.grid.medium_links import MediumLinks, line_room
from neurde.lattice import Lattice
from neurde.lattice.dd_indices import build_dd_streaming_source_indices
from neurde.lattice.link_indices import shifted_cell_indices
from neurde.logging.stdio import NeurdeProcessLog
from neurde.runtime.distributed.layout import DomainDecomposition
from neurde.solver.lbm.stream.gather import (
    flat_pull_index,
    gather_pulled,
    gather_pulled_dd_sequential,
    pull_flat,
)
from neurde.solver.lbm.stream.interpolation import (
    BSplineKernel,
    InterpolationKernel,
    LagrangeKernel,
    Taps,
    kernel_from_config,
    shifted,
    shifted_within,
)

_logger = NeurdeProcessLog(__name__)

type DDIndexCacheKey = tuple[
    int,
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    torch.device,
]
"""``(batch_size, local_grid, halo_widths, sharded_axes, periodic_axes, device)``."""


@dataclass(frozen=True, slots=True)
class StreamTap:
    """
    One whole-cell pull of the stream, with the cells every link is pulled from.

    The pull has a weight. A displacement that is not a whole number of cells is a
    weighted sum of a few of these. They are at the whole displacements around it, the
    nodes of the kernel along the link.

    Args:
        spatial_indices: Per axis, the cell each link is pulled from, ``(1, Q, *grid)``.
        weight: Each link's own weight of the pull, ``(1, Q, *grid)``
            (`MediumLinks.split`). None is a pull of weight one.
        coefficients: Whether the pull is of the spline's coefficients (the field
            filtered along each link, `StandardStream.link_coefficients`) and not of the
            field itself.
        flat: The same pull as one table over a flattened population
            (`flat_pull_index`), for a pull on the grid the tables are of. None for the
            halo-padded tables of a domain decomposition, which are gathered by advanced
            index.
    """

    spatial_indices: tuple[torch.Tensor, ...]
    weight: torch.Tensor | None
    coefficients: bool = False
    flat: torch.Tensor | None = None

    @classmethod
    def on_grid(
        cls,
        spatial_indices: tuple[torch.Tensor, ...],
        weight: torch.Tensor | None,
        coefficients: bool = False,
    ) -> "StreamTap":
        """
        Build a pull whose source has the extent of its destination.

        Args:
            spatial_indices: Per axis, the cell each link is pulled from, ``(1, Q, *grid)``.
            weight: Each link's own weight of the pull. None is a pull of weight one.
            coefficients: Whether the pull is of the spline's coefficients.

        Returns:
            The pull, with its flat table built from *spatial_indices*.
        """
        return cls(
            spatial_indices, weight, coefficients, flat_pull_index(spatial_indices)
        )


@dataclass(frozen=True, slots=True)
class LinkPull:
    """
    One whole-step pull the links make, before it is tabulated as a `StreamTap`.

    `StandardStream.link_pulls` lists these. The tabulation turns the cells a pull names
    into a `StreamTap`.

    Args:
        steps: Whole cells each link is pulled from, ``(1, 1 or Q, *grid)``. None is the
            lattice's own links.
        weight: Each link's own weight of this pull, ``(1, Q, *grid)``. None is weight
            one.
        coefficients: Whether the pull is of the spline's coefficients and not of the
            field itself.
    """

    steps: torch.Tensor | None
    weight: torch.Tensor | None
    coefficients: bool = False


class StandardStream(nn.Module):
    """
    The streaming of the LBM: each collided population moves along its link.

    A population moves to the neighbouring node. Where the lattice has a fractional shift
    or a link has a scale, it moves by an interpolated pull (`link_pulls`).

    Args:
        config: The stream settings: the interpolation kernel and the gather mode
            (``sequential`` or ``vectorized``).
        lattice: The lattice whose links the populations move along.
        dist_labels: The labels of the populations to stream.
        numeric: The device and the precision of the run.
    """

    lattice: Lattice
    numeric: Numeric
    config: LBMSolverConfig
    kernel: InterpolationKernel
    dist_labels: Sequence[str]
    periodic_axes: frozenset[int]
    """
    The axes that wrap, set by the boundary conditions.

    Every axis wraps until a boundary policy is attached. An empty set means every axis
    is open.
    """
    domain_decomposition: DomainDecomposition
    dd_stage_sync_debug: bool
    spatial_grid: tuple[int, ...]
    """The grid the gather tables are built for, set by `initialize_streaming`."""
    fluid: torch.Tensor | None
    """
    The fluid cells ``(*grid)`` of a run with obstacles.

    The fractional shift keeps its populations inside them
    (:func:`~neurde.solver.lbm.stream.interpolation.shifted_within`). ``None`` means
    every cell is fluid.
    """

    def __init__(
        self,
        config: LBMSolverConfig,
        lattice: Lattice,
        dist_labels: Sequence[str],
        numeric: Numeric,
    ) -> None:
        super().__init__()
        self.config = config
        self.lattice = lattice
        self.dist_labels = dist_labels
        self.numeric = numeric
        self.periodic_axes = frozenset(range(lattice.D))
        self.domain_decomposition = DomainDecomposition.disabled()
        self.dd_stage_sync_debug = False

        self.kernel = kernel_from_config(config.interpolation, numeric)

        # The shifted axes and how the kernel displaces each, found once the grid is
        # known (`initialize_streaming`): axis -> integer shifts and weights.
        self.shift_taps: dict[int, Taps] = {}
        self.register_buffer("fluid", None, persistent=False)

        # How far each link goes in a step and where it crosses an interface; None on the
        # lattice's own links. Set by the solver from the physics before
        # `initialize_streaming` builds the gather tables; the stream does not look at
        # the physics itself.
        self.link_geometry: MediumLinks | None = None
        self.gather = config.gather
        # Cached DD tables only for vectorized gather (sequential uses
        # broadcast 1-D indices and never materializes (B,Q,*local) tables).
        self.dd_index_cache_key: DDIndexCacheKey | None = None
        self.dd_q_indices: torch.Tensor | None = None
        self.dd_spatial_indices_minus: tuple[torch.Tensor, ...] | None = None
        self.taps: list[StreamTap] = []
        self.prefilter_symbol: torch.Tensor | None = None

    def confine(self, fluid: torch.Tensor) -> None:
        """
        Keep the fractional shift from moving a population across a solid cell.

        The method writes in place once there is a mask, so an obstacle that moves does
        not make the compiled step see a new tensor.

        Args:
            fluid: The cells that hold gas, ``(*grid)``.
        """
        if self.fluid is None:
            self.fluid = fluid.clone()
        else:
            self.fluid.copy_(fluid)

    def calculate_stream_indices(
        self, steps: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, ...]:
        """
        Precompute the pull gather indices with per-axis periodicity.

        Per axis, the result holds the cells a cell pulls from, ``(1, Q, *grid)``
        (:func:`~neurde.lattice.link_indices.shifted_cell_indices`). A cell pulls from
        ``steps`` lattice vectors away. Axes in ``periodic_axes`` wrap with ``%``. Other
        axes clamp to the face, so opposite open boundaries are never mixed.

        Args:
            steps: Whole cells each link is pulled from, ``(1, 1, *grid)``, or
                ``(1, Q, *grid)`` for a number of cells each link has. None is one, the
                lattice's own links.

        Returns:
            One index tensor per axis. Each names the cell a link is pulled from.
        """
        return shifted_cell_indices(
            self.spatial_grid,
            self.lattice.integer_links,
            sign=-1,
            periodic_axes=self.periodic_axes,
            steps=steps,
        )

    def interpolate_lattice_shift(self, fields: Fields) -> None:
        """
        Displace every collided population of *fields* by the fractional shifts.

        The shifts are ``lattice.shifts``. The method displaces axis by axis with the
        configured interpolation kernel. A shift along an axis is the weighted sum of the
        kernel's integer shifts of the field (`interpolation.shifted`). On a periodic axis
        the field wraps, so the sum of a population is conserved exactly. On an open axis
        it holds its edge value.

        Args:
            fields: The carrier. The method replaces its collided populations in place.
        """
        dists = fields.dists
        periodic_axes = self.periodic_axes
        for lbl in self.dist_labels:
            lbl_coll = f"{lbl}_collided"
            for dim_idx, taps in self.shift_taps.items():
                periodic = dim_idx in periodic_axes
                if self.fluid is None:
                    dists[lbl_coll] = shifted(
                        dists[lbl_coll], taps, dim=2 + dim_idx, periodic=periodic
                    )
                else:
                    dists[lbl_coll] = shifted_within(
                        dists[lbl_coll],
                        taps,
                        dim=2 + dim_idx,
                        periodic=periodic,
                        fluid=self.fluid,
                    )

    def dd_tables(
        self, batch_size: int, domain_decomposition: DomainDecomposition
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """
        Return the source tables of a vectorized gather on a decomposed domain.

        The method builds the tables on first use. It builds them again when the batch, the
        layout, the periodic axes or the device change.

        Args:
            batch_size: The batch size ``B`` of the populations.
            domain_decomposition: The layout of the run.

        Returns:
            The tables ``(q_indices, spatial_minus)``. ``q_indices`` is ``(B, Q, *local)``.
            ``spatial_minus`` holds one ``(B, Q, *local)`` index tensor per axis, for the
            cells the links are pulled from on the halo-padded tile.
        """
        local_grid = tuple(domain_decomposition.local_grid)
        halo_widths = tuple(domain_decomposition.halo_widths)
        sharded_axes = tuple(domain_decomposition.sharded_axes)
        periodic_axes = self.periodic_axes
        key: DDIndexCacheKey = (
            batch_size,
            local_grid,
            halo_widths,
            sharded_axes,
            tuple(sorted(periodic_axes)),
            self.numeric.device,
        )
        if key != self.dd_index_cache_key:
            lattice_units = self.lattice.links
            assert lattice_units is not None
            self.dd_q_indices, self.dd_spatial_indices_minus = (
                build_dd_streaming_source_indices(
                    batch_size=batch_size,
                    lattice_units=lattice_units,
                    device=self.numeric.device,
                    local_grid=local_grid,
                    halo_widths=list(halo_widths),
                    sharded_axes=list(sharded_axes),
                    periodic_axes=periodic_axes,
                )
            )
            self.dd_index_cache_key = key
        assert self.dd_q_indices is not None
        assert self.dd_spatial_indices_minus is not None
        return self.dd_q_indices, self.dd_spatial_indices_minus

    @property
    def shift_spatial_indices_minus(self) -> tuple[torch.Tensor, ...] | None:
        """The cells of the first pull, the only one for whole displacements."""
        return self.taps[0].spatial_indices if self.taps else None

    def initialize_streaming(self, spatial_grid: Sequence[int]) -> None:
        """
        Build the shift taps and the gather tables for a grid.

        Under domain decomposition the method builds no pull tables. It resets the cached
        tables of the vectorized gather, which :meth:`dd_tables` rebuilds on first use.

        Args:
            spatial_grid: The cells per axis of the grid the tables are built for.

        Raises:
            NotImplementedError: If ``lattice.shifts`` needs a higher-order interpolation
                under domain decomposition.
        """
        # Keep spatial_grid as Python ints to avoid Tensor.item() usage in
        # compiled streaming paths.
        self.spatial_grid = tuple(spatial_grid)
        # Python numbers only — avoid tensor truthiness / .item() in compiled advect.
        self.shift_taps = {
            axis: self.kernel.taps(float(self.lattice.shifts[axis]))
            for axis in range(len(self.spatial_grid))
            if abs(float(self.lattice.shifts[axis])) > self.numeric.eps
        }
        if (
            self.shift_taps
            and self.kernel.degree > 1
            and self.domain_decomposition.enabled
        ):
            raise NotImplementedError(
                "a higher-order interpolation of lattice.shifts needs a halo as wide as "
                "its stencil; solver.interpolation.degree must be 1 under domain "
                "decomposition"
            )
        self.dd_index_cache_key = None
        self.dd_q_indices = None
        self.dd_spatial_indices_minus = None

        # Under DD, sequential gather builds per-q 1-D indices; vectorized
        # caches halo-aware tables via :meth:`dd_tables`. Calculators
        # still call ``build_dd_streaming_source_indices`` themselves.
        if self.domain_decomposition.enabled:
            if self.gather == "vectorized":
                _logger.warning(
                    "solver gather=vectorized uses more peak VRAM than "
                    "gather=sequential (fat DD tables). Prefer gather=sequential for "
                    "large 3D / memory-limited runs (e.g. solver.gather=sequential)."
                )
            self.taps = []
            return

        self.taps = []
        for pull in self.link_pulls():
            minus = self.calculate_stream_indices(pull.steps)
            self.taps.append(StreamTap.on_grid(minus, pull.weight, pull.coefficients))
        self.prefilter_symbol = (
            self.spectral_prefilter()
            if any(tap.coefficients for tap in self.taps)
            else None
        )

    def link_pulls(self) -> list[LinkPull]:
        """
        List each whole-cell pull the links make.

        A pull holds whole cells and weights, ``(1, Q, *grid)``, each link's own. It also
        says whether the pull is of the spline's coefficients.

        The lattice's own links, or whole displacements, are one pull of weight one. A
        fraction of a cell is interpolated along the link. The value at the departure
        point ``x - d_i e_i`` is a weighted sum. It sums the cells ``x - s e_i`` of a
        stencil of ``degree + 1`` consecutive whole steps ``s``
        (`LagrangeKernel.masked_weights`).
        Each of these cells is a pull of its own. Here ``d_i`` is the distance the link
        covers in a step. `MediumLinks.split` gives it as the scale at its path's
        midpoint, which is the cell's ``n`` in a uniform region. The weights sum to one, so a uniform
        displacement of a periodic field conserves its sum.

        The stencil is centred on the departure point, so it reaches the cells ahead of the
        cell as well as behind it. The method cuts it where the link meets the end of its
        medium (`line_room`: an interface, or an open face). The cut stencil does not reach
        past either, and is then at most of degree `CUT_STENCIL_DEGREE`. A stencil that
        leans to one side amplifies the modes it should damp. ``|H|`` of a centred stencil
        is at most 1, of a cut one 1.18 at degree 3 and 2.5 at degree 5. A departure point
        between the last cell of the medium and the interface is taken at that cell. A
        population is interpolated only in its own medium. What crosses an interface is the
        physics'.

        A `BSplineKernel` interpolates the links that `spline_cells` selects from the
        spline's coefficients, the field filtered once along each link. It makes
        ``degree + 1`` pulls of the filtered field, weighted by ``B(t - s)`` at the
        departure point ``t`` ([@Unser1993a; @Unser1993b; @Thevenaz2000]). The filter is the same for
        every cell and every fraction, so only the weights are per cell.

        Returns:
            The pulls, in the order of the taps of the stream.

        Raises:
            NotImplementedError: If a link scale has a fraction under domain
                decomposition.
        """
        links = self.lattice.integer_links
        geometry = self.link_geometry
        if geometry is None:
            return [LinkPull(None, None)]
        steps, fraction = geometry.split(links)
        if not bool(fraction.any()):
            return [LinkPull(steps, None)]
        if self.domain_decomposition.enabled:
            raise NotImplementedError(
                "a link scale with a fraction needs a halo as wide as the interpolation "
                "stencil; domain decomposition is not supported"
            )
        kernel = self.kernel
        if kernel.degree < 3:
            _logger.warning(
                "a link scale with a fraction is interpolated with degree "
                f"{kernel.degree}, which damps a wave of 46 points per wavelength "
                "as strongly as Q of 1e4 or less; set solver.interpolation.degree=3 or "
                "more for an acoustic medium"
            )
        dtype = self.numeric.dtype
        room = self.line_room()
        own = torch.ones_like(fraction, dtype=torch.bool)
        pulls: list[LinkPull] = []
        if isinstance(kernel, BSplineKernel):
            spline = self.spline_cells(kernel, steps, fraction, room)
            first = steps + kernel.offsets[0]
            for j, weight in enumerate(kernel.weights(fraction - kernel.offsets[0])):
                if bool((weight * spline).any()):
                    pulls.append(LinkPull(first + j, (weight * spline).to(dtype), True))
            own = ~spline
        degree = kernel.degree
        if room is not None and degree > CUT_STENCIL_DEGREE:
            behind, ahead = room
            natural = torch.minimum(steps, behind) + LagrangeKernel(degree).offsets[0]
            cut = (natural < -ahead) | (natural + degree > behind)
            pulls += self.lagrange_pulls(
                CUT_STENCIL_DEGREE, steps, fraction, room, cut & own
            )
            own = own & ~cut
        return self.lagrange_pulls(degree, steps, fraction, room, own) + pulls

    def lagrange_pulls(
        self,
        degree: int,
        steps: torch.Tensor,
        fraction: torch.Tensor,
        room: tuple[torch.Tensor, torch.Tensor] | None,
        where: torch.Tensor,
    ) -> list[LinkPull]:
        """
        Build the Lagrange pulls of degree *degree* of the links *where*.

        The stencil of ``degree + 1`` whole steps is centred on the departure point and
        moved to lie inside *room*. Where it cannot lie inside, the method leaves out the
        nodes outside it (`link_pulls`).

        Args:
            degree: The degree of the Lagrange kernel.
            steps: Whole cells each link covers in a step, ``(1, 1 or Q, *grid)``.
            fraction: The fraction of a cell beyond *steps*, same shape as *steps*.
            room: The whole steps each link can go ``(behind, ahead)`` of each cell
                (`line_room`). None where nothing stops a link.
            where: The links to interpolate, a bool tensor, ``(1, 1 or Q, *grid)``.

        Returns:
            One pull for each node of the stencil that has a weight somewhere.
        """
        dtype = self.numeric.dtype
        kernel = LagrangeKernel(degree)
        target = steps.to(dtype) + fraction
        valid = None
        if room is None:
            start = target.floor().long() + kernel.offsets[0]
        else:
            behind, ahead = room
            target = torch.minimum(target, behind.to(dtype))
            start = target.floor().long() + kernel.offsets[0]
            start = torch.maximum(torch.minimum(start, behind - degree), -ahead)
            valid = [
                (start + j <= behind) & (start + j >= -ahead) for j in range(degree + 1)
            ]
        weights = (
            torch.where(where, weight, 0.0)
            for weight in kernel.masked_weights(target - start, valid)
        )
        return [
            LinkPull(start + j, weight.to(dtype))
            for j, weight in enumerate(weights)
            if bool(weight.any())
        ]

    def spline_cells(
        self,
        kernel: BSplineKernel,
        steps: torch.Tensor,
        fraction: torch.Tensor,
        room: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        """
        Select the links, at each cell, whose departure point the spline interpolates.

        These are the links with a fraction of a cell. For them, every cell that the
        filtered coefficients of the spline read from lies in the cell's own region and
        inside the domain.

        A coefficient is the field filtered along the link over the prefilter's reach
        (`BSplineKernel.prefilter`). Across an interface or an open face, where the field
        jumps, it therefore carries the other side. The line of the link from the stencil's
        first node, less that reach, to its last, plus that reach, must be free
        (`line_room`). Everywhere else the Lagrange kernel of the same degree interpolates
        the link, restricted to its own medium.

        Args:
            kernel: The B-spline kernel.
            steps: Whole cells each link covers in a step, ``(1, 1 or Q, *grid)``.
            fraction: The fraction of a cell beyond *steps*.
            room: The whole steps each link can go ``(behind, ahead)`` of each cell
                (`line_room`). None where nothing stops a link.

        Returns:
            A bool tensor, ``(1, Q, *grid)``, true where the spline interpolates.
        """
        eligible = fraction > 0
        if room is None:
            return eligible.expand(-1, self.lattice.Q, *fraction.shape[2:])
        behind, ahead = room
        reach = kernel.prefilter.offsets[-1]
        low, high = kernel.offsets[0], kernel.offsets[-1]
        return (
            eligible
            & (steps + high + reach <= behind)
            & (reach - (steps + low) <= ahead)
        )

    def line_room(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """
        Return the whole steps each link can go ``(behind, ahead)`` of each cell.

        A link stops where it meets an interface (`MediumLinks.reach`) or leaves the domain
        across an open face. Ahead is behind of the opposite link.

        Returns:
            The pair ``(behind, ahead)``, each ``(1, Q, *grid)``. None where nothing stops
            a link.
        """
        device = self.numeric.device
        links = self.lattice.integer_links.to(device)
        periodic = self.periodic_axes
        geometry = self.link_geometry
        return line_room(
            links,
            tuple(self.spatial_grid),
            periodic,
            None if geometry is None else geometry.reach(links, periodic),
        )

    def spectral_prefilter(self) -> torch.Tensor:
        """
        Compute the response of the prefilter of each link at the grid's wavenumbers.

        The wavenumbers are those of a real transform of the grid. The line of a link
        ``e`` multiplies the mode ``k`` by the response at the angle ``e . k``.

        Returns:
            The response, ``(1, Q, *grid[:-1], grid[-1] // 2 + 1)``.
        """
        kernel = self.kernel
        assert isinstance(kernel, BSplineKernel)
        links = self.lattice.integer_links
        grid = tuple(self.spatial_grid)
        device = self.numeric.device
        axes = [
            torch.fft.fftfreq(n, dtype=torch.float64, device=device) for n in grid[:-1]
        ]
        axes.append(torch.fft.rfftfreq(grid[-1], dtype=torch.float64, device=device))
        waves = torch.meshgrid(*axes, indexing="ij")
        links = links.to(device=device, dtype=torch.float64)
        angles = [
            links[:, axis].reshape(-1, *[1] * len(grid)) * wave[None]
            for axis, wave in enumerate(waves)
        ]
        theta = 2.0 * math.pi * torch.stack(angles).sum(dim=0)
        return kernel.prefilter_response(theta)[None].to(self.numeric.dtype)

    def link_coefficients(self, populations: torch.Tensor) -> torch.Tensor:
        """
        Compute the spline coefficients of *populations*.

        The prefilter of `solver.interpolation` (`BSplineKernel.prefilter_response`)
        filters each link's population along the line of the link. The method applies it
        in the Fourier domain, where it is one product per mode and link
        (`spectral_prefilter`). This takes a few transforms in place of a sum of 2 x 18 or
        2 x 28 shifts of the field per link.

        The field wraps on every axis. The cells near a face that `spline_cells` leaves out
        never see this. The response is the filter's whole tail, not the taps
        `BSplineKernel.prefilter` cuts it to. The rest link is on no line, and the response
        is one at zero.

        Args:
            populations: The populations, ``(B, Q, *grid)``.

        Returns:
            The coefficients, same shape as *populations*.
        """
        assert self.prefilter_symbol is not None
        dims = tuple(range(2, populations.dim()))
        return torch.fft.irfftn(
            torch.fft.rfftn(populations, dim=dims) * self.prefilter_symbol,
            s=populations.shape[2:],
            dim=dims,
        )

    def map_tables(self, update: Callable[[torch.Tensor], torch.Tensor]) -> None:
        """
        Replace every table of every pull by *update* of it.

        The tables are the cells and the weights. A boundary condition that rewrites the
        pulls of its face calls this.

        Args:
            update: The map from a table to its replacement.
        """
        self.taps = [
            StreamTap.on_grid(
                tuple(update(indices) for indices in tap.spatial_indices),
                None if tap.weight is None else update(tap.weight),
                tap.coefficients,
            )
            for tap in self.taps
        ]

    def batch_indices(self, batch_size: int, grid: tuple[int, ...]) -> torch.Tensor:
        """
        Build the batch index tensor of a vectorized gather.

        Args:
            batch_size: The batch size ``B``.
            grid: The cells per axis.

        Returns:
            The batch index of each element, ``(B, Q, *grid)``.
        """
        batch = torch.arange(batch_size, device=self.numeric.device)
        batch = batch.view(*([batch_size, 1] + [1] * len(grid)))
        return batch.expand(batch_size, self.lattice.Q, *grid)

    def pull(self, field: torch.Tensor) -> torch.Tensor:
        """
        Return *field* as each link sees it.

        Each link sees the value at the cell it is pulled from.

        The pull is the same gather the populations take, tables that the boundary
        conditions edited included. A quantity of the cells a population leaves therefore
        lines up with it.

        Args:
            field: The field to pull, ``(B, 1, *grid)``.

        Returns:
            The pulled field, ``(B, Q, *grid)``.

        Raises:
            NotImplementedError: If the domain is decomposed.
        """
        if self.domain_decomposition.enabled:
            raise NotImplementedError(
                "pulling a field through the stream needs the single-rank gather tables"
            )
        grid = tuple(self.spatial_grid)
        return self.weighted_pull(field.expand(-1, self.lattice.Q, *grid), self.taps)

    def weighted_pull(
        self,
        src: torch.Tensor,
        taps: list[StreamTap],
        dd_indices: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """
        Gather *src* by each of *taps* and sum the pulls with their weights.

        Args:
            src: The populations to gather, ``(B, Q, *grid)``.
            taps: The pulls to gather and sum.
            dd_indices: The ``(batch, q)`` tables that a tap without a flat table is
                gathered with, those of a domain decomposition. None when every tap has a
                flat table.

        Returns:
            The weighted sum of the pulls, ``(B, Q, *grid)``.
        """
        pulled: torch.Tensor | None = None
        filtered: torch.Tensor | None = None
        for tap in taps:
            source = src
            if tap.coefficients:
                if filtered is None:
                    filtered = self.link_coefficients(src)
                source = filtered
            if tap.flat is not None:
                part = pull_flat(source, tap.flat)
            else:
                assert dd_indices is not None
                part = gather_pulled(
                    source,
                    batch_indices=dd_indices[0],
                    q_indices=dd_indices[1],
                    spatial_indices=tap.spatial_indices,
                )
            if tap.weight is not None:
                part = tap.weight * part
            pulled = part if pulled is None else pulled + part
        assert pulled is not None
        return pulled

    def check_gather_bounds(
        self, src: torch.Tensor, tap: StreamTap, label: str
    ) -> None:
        """
        Check that every table of *tap* names a cell inside *src*.

        This is the domain-decomposition stage-sync debug check. It reads the tables back
        from the device.

        Args:
            src: The populations of *label*, ``(B, Q, *grid)``.
            tap: The pull whose tables the method checks.
            label: The label of the populations, for the message.

        Raises:
            RuntimeError: If a table names a cell outside *src*.
        """
        for dim_idx, src_idx in enumerate(tap.spatial_indices):
            max_valid = src.shape[2 + dim_idx] - 1
            min_idx = int(torch.min(src_idx).item())
            max_idx = int(torch.max(src_idx).item())
            if min_idx < 0 or max_idx > max_valid:
                raise RuntimeError(
                    f"[dd-sync-debug] stream index out of bounds for {label} "
                    f"axis={dim_idx}: min={min_idx} max={max_idx} "
                    f"valid=[0,{max_valid}] source_shape={tuple(src.shape)} "
                    f"spatial_grid={self.spatial_grid}"
                )

    def forward(self, fields: Fields) -> Fields:
        """
        Stream every collided population of *fields* along its link.

        The method first applies the fractional lattice shift. It then reads each
        ``<label>_collided`` population and replaces the population ``<label>`` with the
        pull of it.

        Args:
            fields: The carrier. The method changes its populations in place.

        Returns:
            *fields*.
        """
        debug_sync = self.dd_stage_sync_debug
        dists = fields.dists
        domain_decomposition = self.domain_decomposition
        use_local_halo_stream = domain_decomposition.enabled
        if use_local_halo_stream:
            target_spatial_grid = tuple(domain_decomposition.local_grid)
        else:
            target_spatial_grid = tuple(self.spatial_grid)

        # Shift lattice values based on lattice shift
        self.interpolate_lattice_shift(fields)
        if debug_sync and self.numeric.device.type == "cuda":
            torch.cuda.synchronize(self.numeric.device)
        # Read batch size without retaining a tensor reference — a live ``probe``
        # would pin pre-stream F across the pop()+gather below.
        lbl0 = self.dist_labels[0]
        if lbl0 in dists:
            batch_size = dists[lbl0].shape[0]
        else:
            batch_size = dists[f"{lbl0}_collided"].shape[0]

        # DD + sequential: O(sum n_d) broadcast indices; never build (B,Q,*local).
        if use_local_halo_stream and self.gather == "sequential":
            periodic_axes = self.periodic_axes
            for lbl in self.dist_labels:
                src = dists[f"{lbl}_collided"]
                old = dists.pop(lbl, None)
                del old
                dists[lbl] = gather_pulled_dd_sequential(
                    src,
                    lattice_units=self.lattice.integer_links,
                    local_grid=target_spatial_grid,
                    halo_widths=list(domain_decomposition.halo_widths),
                    sharded_axes=list(domain_decomposition.sharded_axes),
                    periodic_axes=periodic_axes,
                )
                del src
                if debug_sync and self.numeric.device.type == "cuda":
                    torch.cuda.synchronize(self.numeric.device)
            return fields

        dd_indices: tuple[torch.Tensor, torch.Tensor] | None = None
        if use_local_halo_stream:
            q_indices, shift_spatial_indices_minus = self.dd_tables(
                batch_size, domain_decomposition
            )
            taps = [StreamTap(shift_spatial_indices_minus, None)]
            dd_indices = (
                self.batch_indices(batch_size, target_spatial_grid),
                q_indices,
            )
        else:
            taps = self.taps

        for lbl in self.dist_labels:
            src = dists[f"{lbl}_collided"]
            if debug_sync:
                for tap in taps:
                    self.check_gather_bounds(src, tap, lbl)
            # Drop the pre-stream field before allocating the gather result so
            # peak VRAM is F_collided (+eq) + new F, not also the old F.
            old = dists.pop(lbl, None)
            del old
            dists[lbl] = self.weighted_pull(src, taps, dd_indices)
            del src
            if debug_sync and self.numeric.device.type == "cuda":
                torch.cuda.synchronize(self.numeric.device)

        return fields
