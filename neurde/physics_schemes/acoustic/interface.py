# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The reflection and transmission of a population that crosses an interface of the medium.

The file holds ``InterfaceScatter``, the links that cross an interface of the acoustic
medium and the law that replaces their populations after the stream. It also holds the
gap correction of the points that lie in the half cell next to an interface. The law is
[@Xia2022, Eqs. 10-11], with the geometry of the phononic lattice solid by interpolation of
[@Huang1994, Eqs. 17-24].

Only ``Acoustic`` physics calls it. It is a separate file because it is the self-contained
derivation of the interface law, and a merge into ``physics.py`` would bury that
derivation under the physics class.

A population that arrives at the cell ``x`` along the link ``i`` departed the step before
from a point on the line of the link. Suppose the interface lies between that point and
``x``. The population then spent part of the step in the medium of ``x``, at the speed of
that medium. It spent the rest in the other medium, at the speed of the other medium. Let
``d`` be the distance from ``x`` to the interface along the link. It is a half integer,
because the interface lies between two cells. The population departed

    d + n_s (1 - d / n_x)

cells away. That is not a cell. The transmitted part is the population there times ``T``.
The code interpolates it linearly between the two cells of the source medium around the
point.

The part of the wave in the destination that the interface reflects into the link started
on the line of the mirror link ``m(i)``. The mirror link is the link with its component
along the interface normal reversed. The reflected part started at ``x + e_i (n_x - 2 d)``
along the normal and at ``x - n_x e_i^t`` along the other axes. The code keeps it half a
cell from the interface. On the departure of the populations from rest, ``g = f - w rho_0``,
the law is::

    g_i(x) = T g'_i(departure) + R g'_{m(i)}(partner)
    R = (Z_s - Z_x) / (Z_s + Z_x)
    T = (n_s / n_x)^2  2 Z_x / (Z_s + Z_x)        Z = rho_0 n

Here ``g'`` is the population after the collision. ``Z = rho_0 c / c_s`` is the impedance.
``R`` is the pressure reflection coefficient. ``2 Z_x / (Z_s + Z_x)`` is the pressure
transmission coefficient. The populations are densities and ``p = c^2 rho'``. The pressure
ratio of the two media is the ``n`` ratio squared, and it is the extra factor of ``T``. The
phononic lattice solid has no such factor, because its particles carry the pressure.
[@Xia2022, Eqs. 10-11] as printed fail under both ways to read them. They give
``T = 1 - R``, which does not conserve the energy of a pressure wave.

Why the law is this one and not the plainer
``g_i(x) = T g'_i(x - n_x e_i) + R g'_{m(i)}(x)``:

* The plain pull treats a population that changed medium as if it had not. Into a faster
  layer the transmitted pulse arrives early, by 3 cells at 1 -> 2 and by 8 at 1 -> 3. The
  reflected pulse arrives late, by about 1. A 1-D toy of the lattice,
  in a probe that is not part of the repository, reproduces this, and the departure above
  removes it.
* The reflected part comes from the tangential displacement of the link and not from the
  cell itself. The two links that exchange populations have to exchange the same two
  populations. With the cell itself, the physics grows without bound on the first oblique
  wave over an impedance contrast.
* The interpolation is linear and never extrapolates. The departure is kept at or past the
  first cell of the source medium. The weights are convex, and the one-step map of the toy
  has spectral radius exactly 1. A cubic one-sided interpolation has 1.07 and blows up.

The distance that the stream gives the link (``MediumLinks.split``) decides which links
cross and where they departed. That distance is ``n_x`` in a uniform layer. In a ramp it
is the scale at the midpoint of the path. A ramp that ends at an interface carries a link
past it a little sooner than the ``n_x`` of the cell would. The two distances must agree on
which links those are. The impedance and ``T`` are the own values of the cell.

A link that does not cross an interface stays exactly as the stream pulled it, unless its
departure lies in a gap (below).

A point that lies in the half cell between an interface and the first node ``x_s`` of its
medium is a *gap*. A gap has no node. Reading ``x_s`` instead puts the wave up to half a
cell early or late at every interface (``docs/kinetic-theory/acoustic.qmd``, "The gaps").
Between parallel layers the code reads such a point as ``x_s`` plus the change of the
equilibrium from ``x_s`` to the point. The change follows from the pressure and the normal
velocity, which are continuous across the interface. They are drawn between ``x_s`` and
the first node ``x_o`` across the interface. The tangential velocity is the own value of
``x_s``. The change is the first-order part of the equilibrium, on the unit links of the
medium of ``x_s``, with ``n`` and ``rho_0`` of that medium::

    g'_i(y) = g'_i(x_s) + w_i (Delta rho + rho_0 e_i . Delta u / theta)
    Delta rho = Delta p / (theta n^2),   Delta u = e_n Delta u_n / n
    Delta q = lambda (q(x_o) - q(x_s)),   lambda = (1 - 2 s) / (1 + r),   q in {p, u_n}

The two terms are densities and not a pressure added to a velocity. ``Delta p / (theta n^2)``
is a density change. ``rho_0 e_i . Delta u / theta`` is the density change of the momentum
moment. They are the two moments of the equilibrium (see the table in ``GapCorrection``).

Every isothermal closure has this part if it conserves mass and momentum and is
``w_i rho`` at rest. The second-order polynomial closure and the entropic closure are such
closures. The correction therefore does not call the closure of the run. It drops what is
of the order of the amplitude of the wave times its velocity. These are the terms of the
closure that are quadratic in ``u``, and ``rho' e_i . Delta u``, which ``rho_0`` in place
of ``rho`` leaves out. The correction is linear in the fluctuations, so it cannot grow with
the wave. A learned closure would differ from it by the error of its own slope. The two
never meet. The code refuses a learned closure wherever the speed varies
(``LearnedEquilibrium.equilibrium``). Where the speed does not vary, ``n = 1`` throughout
and every point that the step reads is a node. ``p`` and the physical ``u`` are the
observables of the step, the fields from which its equilibrium was built
(``Acoustic.after_stream``). Away from a source they are the moments of the populations
that the stream pulls. At a source they carry the half step of the source
(``half_step_moments``).

``s`` is the distance of the point from the interface, in ``(0, 1/2)``
(``distance_to_interface`` below). The line bends at the interface by the jump of the slope
of the field at normal incidence. ``r`` is the ratio of the slopes on the two sides. For
``p`` it is ``rho_0(x_o) / rho_0(x_s)``, because ``grad p / rho_0`` is continuous. For
``u_n`` it is ``K(x_s) / K(x_o)`` with ``K = rho_0 n^2``, because ``K du_n/dn`` is
continuous. At ``s = 1/2`` the correction is zero. At rest it is zero too. The
non-equilibrium part stays the part of the node, so no grid-scale mode is extrapolated. A
linear extrapolation of the whole population grows. Three points can lie in a gap, and the
code corrects each of them:

* The departure of the transmitted part (``InterfaceScatter.departure_gap``).
* The partner of the reflected part (``InterfaceScatter.partner_gap``).
* The own departure of the stream on a link that does not cross. Such a link covers between
  ``first - 1`` and ``first - 1/2`` cells, where ``first`` is the first step that leaves
  the medium. Its departure lies past the last node ``x_s`` of its medium. The stream
  reads it at ``x_s`` (``StandardStream.lagrange_pulls``). The distance is
  ``s = first - 1/2 - covered`` (``InterfaceScatter.stream_gap``).

With all three corrections, a pulse crosses twelve contrasts within 0.06 cells of its exact
time. It crosses 1 -> 3 within 0.08 cells, transmitted and reflected. Without them the
error is up to 0.91. Any two of the three, or a straight line instead of the bent one,
leave 0.26 cells or more. A staircase keeps the nearest node, because its facets were not
measured. A dipping layer and a medium read from files are staircases.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from neurde.grid.medium_links import UNBOUNDED_REACH
from neurde.utils.tensor import apply_axis_periodicity

if TYPE_CHECKING:
    from torch import Tensor

    from neurde.lattice import Lattice
    from neurde.physics_schemes.acoustic.medium import MediumGrid
    from neurde.solver.lbm.stream.fixed.standard import StandardStream


@dataclass(frozen=True, slots=True)
class Cells:
    """
    One weighted gather of the crossing links: the cell on each axis and its weight.

    Args:
        index: The cell index along each axis, one tensor of shape ``(N,)`` per axis.
        weight: The weight of the cell in the gather, of shape ``(N,)``.
    """

    index: tuple[Tensor, ...]
    weight: Tensor


@dataclass(frozen=True, slots=True)
class GapCorrection:
    """
    The correction of the gathers whose point lies in a gap.

    The correction is the first-order change of the equilibrium of the population. The
    change runs from the nearest node of the medium of the point to the point. The code
    draws the pressure and the normal velocity between that node and the first node across
    the interface. The correction is a number per gather. It is added to the population
    that is read at the nearest node::

        density_per_pressure * (p[node_across] - p[nearest_node])
        + density_per_velocity * (u_n[node_across] - u_n[nearest_node])

    **Why a pressure and a velocity can be added.** They are not added. Each is
    multiplied by a factor that turns it into a mass density, which a population is. The
    two densities are added. The two densities are the mass moment and the momentum moment
    of the equilibrium, ``w_i (rho' + rho_0 e_i . u / theta)``. Every lattice Boltzmann
    equilibrium is this sum. The units are the units of the lattice. ``theta`` is a
    velocity squared, ``e_i`` and ``u`` are velocities, ``n`` is a ratio, and
    ``p = c^2 rho'`` with ``c^2 = theta n^2``:

    ===============  ===============================  ===============================
    Field            Factor                           Result
    ===============  ===============================  ===============================
    ``Delta p``      ``1 / (theta n^2)``              ``Delta rho'``, a density
    ``Delta u_n``    ``rho_0 e_n / (theta n)``        ``rho_0 e_n . Delta u / theta``,
                                                      ``Delta u = Delta u_n / n`` on
                                                      the unit links, a density
    ===============  ===============================  ===============================

    Along a link both terms belong to one wave. For a plane wave that moves along the
    link, ``u_n = c rho' / rho_0``. The velocity term is then ``e_n / sqrt(theta)`` times
    the pressure term, so neither is an independent quantity. The factors also carry the
    weight ``w_i`` of the link, the weight of the node in its gather, and the fraction of
    the bent line that the point is from the node (``lambda`` of the module docstring).

    Args:
        entry: The scatter entry that each correction adds to, of shape ``(M,)``. See
            ``summed``. The stream adds its own corrections where they arrive, see
            ``InterfaceScatter.stream_cell``.
        link: The link of the population that each correction is for, of shape ``(M,)``.
        nearest_node: The node of the medium of the point that is nearest the interface,
            where the point is read. One tensor of shape ``(M,)`` per axis.
        node_across: The first node across the interface from ``nearest_node``. One
            tensor of shape ``(M,)`` per axis.
        density_per_pressure: The factor that turns the pressure difference between the
            two nodes into a density, of shape ``(M,)``. It is
            ``a w_i lambda_p / (theta n^2)``, with ``a`` the weight of the node in its
            gather and ``n`` the value of its medium.
        density_per_velocity: The factor that turns the difference of the physical normal
            velocity between the two nodes into a density, of shape ``(M,)``. It is
            ``a w_i rho_0 e_i.n lambda_u / (theta n)``.
        normal_axis: The axis of the normal of the interfaces.
    """

    entry: Tensor
    link: Tensor
    nearest_node: tuple[Tensor, ...]
    node_across: tuple[Tensor, ...]
    density_per_pressure: Tensor
    density_per_velocity: Tensor
    normal_axis: int

    @classmethod
    def of(
        cls,
        medium: MediumGrid,
        weights: Tensor,
        links: Tensor,
        theta: float,
        *,
        entry: Tensor,
        link: Tensor,
        gather_weight: Tensor,
        distance_to_interface: Tensor,
        nearest_node: Tensor,
        node_across: Tensor,
    ) -> GapCorrection:
        """
        Build the correction of the points that lie in a gap, in a medium.

        Args:
            medium: The medium with parallel layers.
            weights: The weights of the lattice, of shape ``(Q,)``.
            links: The links of the lattice, of shape ``(Q, D)``.
            theta: The lattice variance ``theta_0``.
            entry: The scatter entry that each point belongs to, of shape ``(M,)``.
            link: The link of the population that is read at each point, of shape
                ``(M,)``.
            gather_weight: The weight of the node of each point in its gather, of shape
                ``(M,)``.
            distance_to_interface: The distance of each point from the interface, in
                cells and in ``(0, 1/2)``, of shape ``(M,)``.
            nearest_node: The node of the medium of each point that is nearest the
                interface, where the point is read, of shape ``(M, D)``.
            node_across: The first node across the interface from ``nearest_node``, of
                shape ``(M, D)``.

        Returns:
            The correction.
        """
        axis = medium.axis
        assert axis is not None
        nearest, across = (
            tuple(nearest_node.unbind(1)),
            tuple(node_across.unbind(1)),
        )
        density, speed = medium.density[0, 0], medium.links.scale[0, 0]
        n_node, density_node = speed[nearest], density[nearest]
        n_across, density_across = speed[across], density[across]
        # the slope of each field jumps at the interface by these ratios
        # (grad p / rho_0 and K du_n/dn are continuous, K = rho_0 n^2)
        pressure_slope_ratio = density_across / density_node
        velocity_slope_ratio = density_node * n_node**2 / (density_across * n_across**2)
        # w_i (rho' + rho_0 e_i . u / theta) on the unit links of the point's medium,
        # rho' = p / (theta n^2) and u = u_physical / n, with the fraction (1 - 2 s) of
        # the bent line that the point is from the node
        first_order = (
            gather_weight * weights[link] * (1.0 - 2.0 * distance_to_interface) / theta
        )
        return cls(
            entry=entry,
            link=link,
            nearest_node=nearest,
            node_across=across,
            density_per_pressure=first_order
            / ((1.0 + pressure_slope_ratio) * n_node**2),
            density_per_velocity=first_order
            * density_node
            * links[link, axis]
            / ((1.0 + velocity_slope_ratio) * n_node),
            normal_axis=axis,
        )

    def __call__(self, pressure: Tensor, velocity: Tensor) -> Tensor:
        """Compute the correction of each gather from the pressure and the velocity."""
        pressure, normal_velocity = pressure[:, 0], velocity[:, self.normal_axis]
        pressure_jump = pressure[:, *self.node_across] - pressure[:, *self.nearest_node]
        velocity_jump = (
            normal_velocity[:, *self.node_across]
            - normal_velocity[:, *self.nearest_node]
        )
        return (
            self.density_per_pressure * pressure_jump
            + self.density_per_velocity * velocity_jump
        )

    def summed(self, pressure: Tensor, velocity: Tensor, entries: int) -> Tensor:
        """
        Sum the corrections onto the gathers.

        Args:
            pressure: The pressure of the step, of shape ``(batch, 1, *grid)``.
            velocity: The physical velocity of the step, of shape ``(batch, D, *grid)``.
            entries: The number of gathers.

        Returns:
            The summed corrections, of shape ``(batch, entries)``.
        """
        change = self(pressure, velocity)
        return change.new_zeros((change.shape[0], entries)).index_add_(
            1, self.entry, change
        )


@dataclass(frozen=True, slots=True)
class InterfaceScatter:
    """
    The links that cross an interface, one entry each, built once from the medium.

    Args:
        link: The link index of each entry, of shape ``(N,)``.
        cell: The cell that each entry arrives at. One tensor of shape ``(N,)`` per axis.
        mirror: The link that a wave on the side of the cell reflects into the link from,
            of shape ``(N,)``.
        transmitted: The transmission factor ``T``, of shape ``(N,)``.
        reflected: The reflection coefficient ``R``, of shape ``(N,)``.
        rest_source: The rest population ``w_i rho_0`` of the medium that the population
            departs from, of shape ``(N,)``.
        rest: The rest population ``w_i rho_0`` of the cell that each entry arrives at,
            of shape ``(N,)``.
        departure: The cells of the source medium that the transmitted part is
            interpolated from.
        partner: The cells on the side of the destination that the reflected part is
            interpolated from.
        departure_gap: The correction of the departures in a gap. ``None`` means that no
            departure lies in a gap.
        partner_gap: The correction of the partners in a gap. ``None`` means that no
            partner lies in a gap.
        stream_gap: The correction of the own departures of the stream in a gap. ``None``
            means that none lies in a gap.
        stream_cell: The cell that each population of ``stream_gap`` arrives at. One
            tensor of shape ``(M,)`` per axis.
    """

    link: Tensor
    cell: tuple[Tensor, ...]
    mirror: Tensor
    transmitted: Tensor
    reflected: Tensor
    rest_source: Tensor
    rest: Tensor
    departure: tuple[Cells, ...]
    partner: tuple[Cells, ...]
    departure_gap: GapCorrection | None = None
    partner_gap: GapCorrection | None = None
    stream_gap: GapCorrection | None = None
    stream_cell: tuple[Tensor, ...] = ()

    @classmethod
    def build(
        cls, medium: MediumGrid, stream: StandardStream, lattice: Lattice, theta: float
    ) -> InterfaceScatter:
        """
        Build the scatter of a medium.

        Args:
            medium: The medium on the grid.
            stream: The standard stream. Its pulls and periodic axes decide which links
                cross an interface.
            lattice: The lattice with integer links.
            theta: The lattice variance ``theta_0``.

        Returns:
            The scatter.

        Raises:
            NotImplementedError: If the stream runs with domain decomposition, or if a
                layer is thinner than a step of its neighbour. A population would then
                cross two interfaces in one step.
        """
        if stream.domain_decomposition.enabled:
            raise NotImplementedError(
                "an interface of the acoustic medium needs the whole grid on one rank: "
                "domain decomposition is not supported"
            )
        density, scale = medium.density, medium.links.scale
        grid = tuple(density.shape[2:])
        rank = len(grid)
        device, dtype = density.device, density.dtype
        links = lattice.links
        assert links is not None
        links = links.to(device).long()
        periodic = stream.periodic_axes
        parallel = medium.parallel

        def wrapped(cells: Tensor) -> Tensor:
            """Wrap each axis of the cells ``(N, D)``, or hold it at its ends."""
            return torch.stack(
                [
                    apply_axis_periodicity(
                        cells[:, a],
                        grid[a],
                        periodic=a in periodic,
                    )
                    for a in range(rank)
                ],
                dim=1,
            )

        def flat(cells: Tensor) -> Tensor:
            index = torch.zeros(len(cells), dtype=torch.long, device=device)
            for a in range(rank):
                index = index * grid[a] + cells[:, a]
            return index

        density_of, speed_of = density.reshape(-1), scale.reshape(-1)
        region_of = medium.links.region.reshape(-1)

        reach = medium.links.reach(links, periodic)
        assert reach is not None
        # the first step back along each link that lands in another region (0: none)
        first = torch.where(reach < UNBOUNDED_REACH, reach + 1, torch.zeros_like(reach))
        # the cells each link covers in a step, the stream's own (`MediumLinks.split`):
        # the cell's n in a uniform layer, the scale at the path's midpoint in a ramp
        steps, fraction = medium.links.split(links)
        covered = steps + fraction
        crossing = (first > 0) & (first.to(dtype) - 0.5 < covered)

        link, *coordinates = crossing[0].nonzero(as_tuple=True)
        cell = torch.stack(coordinates, dim=1)
        step_of = links[link]
        entry = (link, *coordinates)
        first_step = first[0][entry]
        reach = covered[0][entry]
        # the distance from the arrival cell to the interface along the link (the
        # docstring's d), a half integer
        to_interface = first_step.to(dtype) - 0.5
        here = flat(cell)
        n_x, density_x, region_x = speed_of[here], density_of[here], region_of[here]
        source = wrapped(cell - step_of * first_step[:, None])
        n_s, density_s = speed_of[flat(source)], density_of[flat(source)]
        impedance_x, impedance_s = density_x * n_x, density_s * n_s
        transmitted = (n_s / n_x) ** 2 * 2.0 * impedance_x / (impedance_s + impedance_x)
        reflected = (impedance_s - impedance_x) / (impedance_s + impedance_x)

        def within(cells: Tensor, region: Tensor, weight: Tensor) -> Tensor:
            """Tell whether the cells that carry a weight are in the region."""
            # Where they are not, the cell is the one that the entry starts from. That is
            # the first cell of its medium along the link, or the arrival cell. Between
            # parallel layers, a layer too thin for a link to cross only one interface in
            # a step is refused.
            inside = (region_of[flat(cells)] == region) | (weight == 0)
            if parallel and not bool(inside.all()):
                raise NotImplementedError(
                    "a layer of the acoustic medium is thinner than a step of its "
                    "neighbour: a population would cross two interfaces in one step, "
                    "which is not applied"
                )
            return inside

        # where the population departed, in steps along the link, and the two cells of
        # the source medium around it
        past_interface = n_s * (1.0 - to_interface / reach)  # in the source medium
        from_first_node = (to_interface + past_interface - first_step).clamp(min=0.0)
        whole_steps = from_first_node.floor()
        departure_steps = first_step + whole_steps.long()
        departure_weight = from_first_node - whole_steps
        region_s = region_of[flat(source)]
        departure: list[Cells] = []
        for later, weight in ((0, 1.0 - departure_weight), (1, departure_weight)):
            if later and not bool((weight != 0).any()):
                continue
            tap = wrapped(cell - step_of * (departure_steps + later)[:, None])
            tap = torch.where(within(tap, region_s, weight)[:, None], tap, source)
            departure.append(Cells(tuple(tap[:, a] for a in range(rank)), weight))

        # the facet the link crosses: the axes along which its last cell in the
        # destination's medium has the other medium for a neighbour. One axis is an axis
        # of the interface's normal (a face of the staircase, or of a layer); several,
        # or none (a lone cell at a corner), make the link's own components the normal
        last = cell - step_of * (first_step - 1)[:, None]
        facing = torch.zeros_like(step_of, dtype=torch.bool)
        for a in range(rank):
            neighbour = last.clone()
            neighbour[:, a] = last[:, a] - step_of[:, a]
            neighbour = wrapped(neighbour)
            facing[:, a] = (step_of[:, a] != 0) & (
                region_of[flat(neighbour)] != region_x
            )
        corner = ~facing.any(dim=1)
        facing[corner] = step_of[corner] != 0
        reflected_step = step_of * (1 - 2 * facing.long())
        mirror = torch.argmax(
            (reflected_step[:, None, :] == links[None, :, :]).all(dim=-1).long(), dim=1
        )

        # where the reflected wave started: half a cell from the interface at the least,
        # along the normal components of the link, and the link's own displacement
        # along the others
        offset = (
            torch.maximum(reach - to_interface, torch.full_like(to_interface, 0.5))
            - to_interface
        )
        nearer = offset.floor()
        normal_weight = offset - nearer
        displaced = cell.to(dtype) - reach[:, None] * step_of.to(dtype)
        lower = displaced.floor()
        upper_weight = displaced - lower
        partner: list[Cells] = []
        nearest: list[tuple[Tensor, Tensor]] = []
        for choice in itertools.product((0, 1), repeat=1 + rank):
            index = torch.empty_like(cell)
            weight = normal_weight if choice[0] else 1.0 - normal_weight
            for a, picked in enumerate(choice[1:]):
                along = cell[:, a] + step_of[:, a] * (nearer.long() + choice[0])
                across = lower[:, a].long() + picked
                index[:, a] = torch.where(facing[:, a], along, across)
                weight = weight * torch.where(
                    facing[:, a],
                    torch.full_like(weight, 0.0 if picked else 1.0),
                    upper_weight[:, a] if picked else 1.0 - upper_weight[:, a],
                )
            if not bool((weight != 0).any()):
                continue
            index = wrapped(index)
            inside = within(index, region_x, weight)
            index = torch.where(inside[:, None], index, cell)
            partner.append(Cells(tuple(index[:, a] for a in range(rank)), weight))
            if not choice[0]:
                nearest.append((index, weight))

        weights = lattice.weights(
            torch.full((1, 1, *[1] * rank), theta, dtype=dtype, device=device)
        ).reshape(-1)

        # the gaps (module docstring), between parallel layers only
        departure_gap = partner_gap = stream_gap = None
        stream_cell: tuple[Tensor, ...] = ()
        if parallel:
            axis = medium.axis
            assert axis is not None

            def gap(
                entry: Tensor,
                link: Tensor,
                gather_weight: Tensor,
                nearest_node: Tensor,
                distance_to_interface: Tensor,
                step_across: Tensor,
            ) -> GapCorrection:
                """Build the correction of the points that lie in a gap."""
                # The points lie ``distance_to_interface`` cells, in ``(0, 1/2)``, from
                # the interface. They are read at ``nearest_node`` ``(M, D)`` with
                # ``gather_weight`` in their gather. ``step_across`` ``(M,)``, +1 or -1,
                # is the step along the normal from that node to the first node across
                # the interface.
                node_across = nearest_node.clone()
                node_across[:, axis] = nearest_node[:, axis] + step_across
                return GapCorrection.of(
                    medium,
                    weights,
                    links,
                    theta,
                    entry=entry,
                    link=link,
                    gather_weight=gather_weight,
                    distance_to_interface=distance_to_interface,
                    nearest_node=nearest_node,
                    node_across=wrapped(node_across),
                )

            # the transmitted part departed past the interface, short of the first node
            # of the source medium, which `departure` reads with weight one
            entries = torch.arange(len(link), device=device)
            departed_in_gap = to_interface + past_interface < first_step
            if bool(departed_in_gap.any()):
                departure_gap = gap(
                    entry=entries[departed_in_gap],
                    link=link[departed_in_gap],
                    gather_weight=torch.ones_like(to_interface[departed_in_gap]),
                    nearest_node=source[departed_in_gap],
                    distance_to_interface=past_interface[departed_in_gap],
                    step_across=step_of[departed_in_gap, axis],
                )
            # the reflected part started less than half a cell from the interface: the
            # partner's nearest nodes are the first of the destination's side
            started_in_gap = reach - to_interface < 0.5
            in_gap = [started_in_gap & (w != 0) for _, w in nearest]
            if any(bool(k.any()) for k in in_gap):
                gathers = list(zip(nearest, in_gap, strict=True))
                partner_gap = gap(
                    entry=torch.cat([entries[k] for k in in_gap]),
                    link=torch.cat([mirror[k] for k in in_gap]),
                    gather_weight=torch.cat([w[k] for (_, w), k in gathers]),
                    nearest_node=torch.cat([at[k] for (at, _), k in gathers]),
                    distance_to_interface=torch.cat(
                        [(reach - to_interface)[k] for k in in_gap]
                    ),
                    step_across=torch.cat([-step_of[k, axis] for k in in_gap]),
                )
            # a link that does not cross, whose stream departure lies past the last node
            # of its own medium: the stream reads that node, clamping the departure to
            # the whole steps behind the cell (`StandardStream.lagrange_pulls`),
            # ``first - 1`` before an interface
            own_departure_in_gap = (
                (first > 0) & ~crossing & (covered > (first - 1).to(dtype))
            )[0]
            if bool(own_departure_in_gap.any()):
                stream_link, *arrival = own_departure_in_gap.nonzero(as_tuple=True)
                stream_step = links[stream_link]
                first_out = first[0][own_departure_in_gap]
                stream_cell = tuple(arrival)
                stream_gap = gap(
                    entry=torch.arange(len(stream_link), device=device),
                    link=stream_link,
                    gather_weight=torch.ones_like(covered[0][own_departure_in_gap]),
                    nearest_node=wrapped(
                        torch.stack(arrival, dim=1)
                        - stream_step * (first_out - 1)[:, None]
                    ),
                    distance_to_interface=first_out.to(dtype)
                    - 0.5
                    - covered[0][own_departure_in_gap],
                    step_across=-stream_step[:, axis],
                )

        return cls(
            link=link,
            cell=tuple(cell[:, a] for a in range(rank)),
            mirror=mirror,
            transmitted=transmitted,
            reflected=reflected,
            rest_source=weights[link] * density_s,
            rest=weights[link] * density_x,
            departure=tuple(departure),
            partner=tuple(partner),
            departure_gap=departure_gap,
            partner_gap=partner_gap,
            stream_gap=stream_gap,
            stream_cell=stream_cell,
        )

    def __call__(
        self, pulled: Tensor, collided: Tensor, pressure: Tensor, velocity: Tensor
    ) -> Tensor:
        """
        Replace each crossing link by its transmitted and reflected parts.

        Args:
            pulled: The populations that the stream pulled. The method writes in place.
            collided: The populations that the stream pulled from.
            pressure: The pressure that the equilibrium of the populations was built from.
                The gap corrections read it.
            velocity: The physical velocity that the equilibrium was built from. The gap
                corrections read it.

        Returns:
            ``pulled``, with the crossing links replaced.
        """
        at_departure = sum(
            gather.weight * collided[:, self.link, *gather.index]
            for gather in self.departure
        )
        if self.departure_gap is not None:
            at_departure = at_departure + self.departure_gap.summed(
                pressure, velocity, len(self.link)
            )
        at_partner = sum(
            gather.weight * collided[:, self.mirror, *gather.index]
            for gather in self.partner
        )
        if self.partner_gap is not None:
            at_partner = at_partner + self.partner_gap.summed(
                pressure, velocity, len(self.link)
            )
        pulled[:, self.link, *self.cell] = (
            self.transmitted * (at_departure - self.rest_source)
            + self.reflected * (at_partner - self.rest)
            + self.rest
        )
        if self.stream_gap is not None:
            pulled[:, self.stream_gap.link, *self.stream_cell] += self.stream_gap(
                pressure, velocity
            )
        return pulled
