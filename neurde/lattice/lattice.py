# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Discrete velocity sets (DdQq) on the precision and the device of a run.

`Lattice` is built from the `VelocitySet` that a name ``D{d}Q{q}`` denotes. The set is a
product of 1-D rules, such as D2Q9, D3Q27, D2Q16, D3Q64, D2Q25 or D2Q49. `Lattice` holds
the nodes of a frame, the peculiar velocities. `get_lattice` and `require_lattice` are the
factory and the check that solvers and physics use.

`velocity_set.py` holds the same sets as plain numbers. The context builder reads the
dimension and the reference temperature from there without building tensors. This file
puts them on a device. LBM and the finite-volume solver both import `Lattice`, so it sits in the lattice
layer and not in a solver package.
"""

from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from neurde.lattice.quadrature import polish_weights
from neurde.lattice.velocity_set import (
    EXACTNESS_TOLERANCE,
    VelocitySet,
    velocity_set,
)

TEMPERATURE_SCAN_SAMPLES = 4097
"""The number of points that `Lattice.temperature_window` scans for positive weights."""

TEMPERATURE_SCAN_SPAN = 4.0
"""How far above the larger of 1 and the reference temperature the scan reaches."""

if TYPE_CHECKING:
    from neurde.config.common.lattice import LatticeConfig
    from neurde.context.numeric import Numeric
    from neurde.kinetic.polynomials.hermite.basis import GradTables
    from neurde.logging import NeurdeProcessLog


def opposite_direction_indices(units: torch.Tensor) -> torch.Tensor:
    """
    Return the index of the opposite channel for each integer lattice unit.

    Args:
        units: The integer link offsets, shape ``(Q, D)``.

    Returns:
        The index of the opposite of each channel, shape ``(Q,)``, dtype ``long``.

    Raises:
        ValueError: If *units* is not 2D or a direction has no unique opposite.
    """
    if units.ndim != 2:
        raise ValueError(f"units must be (Q, D); got shape {tuple(units.shape)}")
    q = units.shape[0]
    opposite = torch.full((q,), -1, dtype=torch.long, device=units.device)
    for i in range(q):
        target = -units[i]
        matches = (units == target).all(dim=-1).nonzero(as_tuple=False).flatten()
        if matches.numel() != 1:
            raise ValueError(
                f"direction {i} with units {units[i].tolist()} has "
                f"{matches.numel()} opposites; need exactly one"
            )
        opposite[i] = int(matches[0].item())
    return opposite


class Lattice:
    """
    A discrete-velocity set on the precision and the device of a run.

    LBM and finite-volume physics share it.

    The `VelocitySet` gives its nodes, weights, links and exactness. What a velocity set
    is, its dimension, size and reference temperature, is a fact of its `VelocitySet`.
    The context builder reads those facts from the config without building tensors. The
    same facts are attributes here, and :func:`require_lattice` derives its capability
    checks from them.

    Args:
        spec: The velocity set, in plain numbers.
        numeric: The precision and device of the run. The tensors of the set use them.
        use_static_weights: Whether `weights` returns the static weights at every
            temperature.
        shifts: The global shift of the velocities, one value per axis. Longer input is
            cut to ``D`` values. `None` means no shift.

    Attributes:
        name: The name of the set, ``D{d}Q{q}``.
        D: The dimension of the velocity set.
        Q: The number of discrete velocities.
        reference_temperature: The lattice reference temperature ``T_L``. It is ``1/3``
            for D1Q3 and the sets built on it, and ``1`` for the Gauss-Hermite sets of
            finite-volume solver. It is the design temperature of the equilibrium weights and of the
            geometric `reference_sound_speed`, ``sqrt(T_L)``.
        shifts: The global shift, shape ``(D,)``.
        static_weights: The weights ``W_q`` of the nodes at the reference temperature,
            shape ``(Q,)``.
        is_shifted: Whether any shift is nonzero.
        hermite_order: The order ``n`` of the Gauss-Hermite rule that the set is exact
            to along every axis. Solvers that need Grad or a high-order moment closure
            request a minimum through :func:`require_lattice`.
        grad_table_cache: The Grad expansion constants of the set by
            ``(grad_abscissae, dtype)``, built on first use
            (`neurde.kinetic.polynomials.hermite.basis.grad_tables`). The set holds them
            and not a module table keyed by the set. A compiled kernel that reads the
            tables guards on the keys of this dict. A weak-keyed module dict loses an
            entry when the set is collected, which changes the keys under a guard that
            is being evaluated.
        inflow_cache: `inflow_channels` by ``(axis, n_out)``, found on first use.
        reflection_cache: `reflected_nodes` by ``axes``, found on first use.
        velocities: The discrete velocities, shape ``(Q, D)``, with the shift added.
        outer_product: The products ``c_i ⊗ c_i``, shape ``(Q, D, D)``.
        links: The integer link offsets for streaming, shape ``(Q, D)``, as
            ``int32``. They are the standard LBM links. The value is `None` when the
            abscissae are not integers, as for the Hermite sets D1Q4 and D2Q16. LBM
            streaming and bounce-back consumers must check it before use.
    """

    spec: VelocitySet
    name: str
    D: int
    Q: int
    reference_temperature: float
    numeric: Numeric
    shifts: torch.Tensor
    static_weights: torch.Tensor
    is_shifted: bool
    use_static_weights: bool

    hermite_order: int

    grad_table_cache: dict[tuple[bool, torch.dtype], GradTables]

    inflow_cache: dict[tuple[int, float], Tensor]

    reflection_cache: dict[tuple[int, ...], Tensor]

    velocities: torch.Tensor

    outer_product: torch.Tensor

    links: Tensor | None = None

    def __init__(
        self,
        spec: VelocitySet,
        numeric: Numeric,
        use_static_weights: bool = False,
        shifts: Sequence[float] | Tensor | None = None,
    ) -> None:
        self.spec = spec
        self.name = spec.name
        self.D = spec.D
        self.Q = spec.Q
        self.reference_temperature = spec.reference_temperature
        self.hermite_order = spec.hermite_order
        self.numeric = numeric
        self.grad_table_cache = {}
        self.inflow_cache = {}
        self.reflection_cache = {}
        self.use_static_weights = use_static_weights

        # Lattice shifts
        if shifts is None:
            self.shifts = self.numeric.zeros((self.D,))
        else:
            self.shifts = self.numeric.tensor(shifts)
        self.shifts = self.shifts[: self.D]

        self.is_shifted = any(
            abs(float(v)) > numeric.eps for v in self.shifts.detach().cpu().tolist()
        )

        nodes = self.numeric.tensor(spec.nodes)
        self.velocities = nodes + self.shifts
        self.static_weights = polish_weights(
            self.numeric.tensor(spec.weights), nodes, self.reference_temperature
        )
        self.links = (
            None
            if spec.links is None
            else torch.tensor(spec.links, dtype=torch.int32, device=self.numeric.device)
        )
        self.outer_product = self.velocities.unsqueeze(2) * self.velocities.unsqueeze(1)
        self._orbit_index = (
            None
            if spec.dynamic is None
            else torch.tensor(
                spec.dynamic.orbit_of, dtype=torch.long, device=self.numeric.device
            )
        )

    def weights(self, temperature: Tensor) -> Tensor:
        """
        Return the node weights at a flow temperature.

        With `use_static_weights` the result is `static_weights`, shape
        ``(1, Q, 1, ...)``. Otherwise it is the Levermore weights of a set whose integer
        nodes stay put. Each weight is a polynomial in the temperature per orbit.

        Args:
            temperature: The flow temperature, shape ``(B, 1, *spatial)`` or ``(B, 1)``.

        Returns:
            The weights, shape ``(B, Q, *spatial)``, or ``(1, Q, 1, ...)`` for static
            weights.
        """
        if not self.use_static_weights:
            return self._dynamic_weights(temperature)
        # Static weights are shared across the batch: broadcasting handles it.
        spatial_ones = [1] * (temperature.ndim - 2 if temperature.ndim >= 2 else self.D)
        return self.static_weights.view(1, self.Q, *spatial_ones)

    def _dynamic_weights(self, temperature: Tensor) -> Tensor:
        """
        Return the Levermore weights at a flow temperature.

        Args:
            temperature: The flow temperature, shape ``(B, 1, *spatial)`` or ``(B, 1)``.

        Returns:
            The weights, shape ``(B, Q, *spatial)``. They are the product over axes of
            the 1-D orbit weights, each a polynomial in ``T``. On the 1-D rule of three
            nodes, ``w = (1 - T, T / 2)``.

        Raises:
            NotImplementedError: If the set has no integer nodes that stay put. Such a
                set, as the Gauss-Hermite set, has its weights only at ``T_L``.
        """
        dynamic = self.spec.dynamic
        if dynamic is None or self._orbit_index is None:
            raise NotImplementedError(
                f"{self.name} has weights only at its reference temperature: "
                "set use_static_weights"
            )
        T = self.numeric.tensor(temperature)
        w_shape = list(T.shape)
        w_shape[1] = self.Q
        if len(T.shape) <= self.D + 1:
            w_shape += [1] * self.D
        block = [w_shape[0], 1, *w_shape[2:]]
        orbit_weights = []
        for coefficients in dynamic.polynomials:
            w = torch.zeros_like(T)
            for c in reversed(coefficients):
                w = w * T + c
            orbit_weights.append(w.reshape(block))
        per_orbit = torch.cat(orbit_weights, dim=1)
        weights = per_orbit.index_select(1, self._orbit_index[:, 0])
        for axis in range(1, self.D):
            weights = weights * per_orbit.index_select(1, self._orbit_index[:, axis])
        return weights.reshape(w_shape)

    @functools.cached_property
    def opposite_channels(self) -> Tensor:
        """
        The ``(Q,)`` index of the channel that runs the other way along each link.

        The property finds the indices once, because the search costs a device sync per
        channel.
        """
        return opposite_direction_indices(self.integer_links)

    def inflow_channels(self, axis: int, n_out: float) -> Tensor:
        """
        Return the channels that point into the domain from a face.

        These are the channels that a stream leaves unknown at the face. The face has
        the outward normal ``n_out`` along *axis*. The function finds them once.
        Selecting by mask is a device sync that a boundary would pay at every step.

        Args:
            axis: The axis of the face normal.
            n_out: The sign of the outward normal along *axis*.

        Returns:
            The indices of the channels that point into the domain.
        """
        key = (axis, n_out)
        if key not in self.inflow_cache:
            moving_in = self.integer_links[:, axis] * n_out < 0
            self.inflow_cache[key] = moving_in.nonzero().flatten()
        return self.inflow_cache[key]

    def reflected_nodes(self, axes: Sequence[int]) -> Tensor:
        """
        Return the index of each node with its components along *axes* reversed.

        The result has shape ``(Q,)``. Entry ``q`` is the index of the node whose
        abscissa is that of node ``q`` with its components along *axes* reversed. All
        axes give a bounce-back. The normal of the wall gives a specular reflection. The
        function finds the result once, as checking that the set is symmetric reads a
        value from the device.

        Args:
            axes: The axes along which the components reverse.

        Returns:
            The index of the reflected node, shape ``(Q,)``.

        Raises:
            ValueError: If the velocity set is not symmetric about the wall.
        """
        key = tuple(axes)
        if key not in self.reflection_cache:
            nodes = self.grad_abscissae
            sign = torch.ones(self.D, dtype=nodes.dtype, device=nodes.device)
            sign[list(key)] = -1.0
            gap = (nodes[:, None, :] * sign - nodes[None, :, :]).abs().amax(dim=-1)
            nearest = gap.argmin(dim=1)
            if float(gap.gather(1, nearest[:, None]).max()) > EXACTNESS_TOLERANCE:
                raise ValueError(
                    "a reflecting wall needs a velocity set symmetric about the wall"
                )
            self.reflection_cache[key] = nearest
        return self.reflection_cache[key]

    def temperature_window(self) -> tuple[float, float] | None:
        """
        Return the admissible flow-temperature window from weight positivity.

        The window is ``(T_min, T_max)``. The function scans `TEMPERATURE_SCAN_SAMPLES`
        points up to `TEMPERATURE_SCAN_SPAN` times the larger of 1 and the reference
        temperature. The bounds are conservative to one scan step.

        Returns:
            The bounds ``(T_min, T_max)``, or `None` for a set without
            temperature-dependent weights, such as the Gauss-Hermite finite-volume lattices.

        Raises:
            ValueError: If the weights are not positive at the reference temperature.
        """
        if self.spec.dynamic is None:
            return None
        lat_ref_temperature = self.reference_temperature
        t_hi = TEMPERATURE_SCAN_SPAN * max(1.0, lat_ref_temperature)
        ts = torch.linspace(
            t_hi / TEMPERATURE_SCAN_SAMPLES,
            t_hi,
            TEMPERATURE_SCAN_SAMPLES,
            dtype=self.numeric.dtype,
            device=self.numeric.device,
        )
        w = self._dynamic_weights(ts.view(-1, 1, *([1] * self.D)))
        positive = (w.reshape(TEMPERATURE_SCAN_SAMPLES, -1) > 0).all(dim=-1)

        idx0 = int(torch.argmin((ts - lat_ref_temperature).abs()))
        if not bool(positive[idx0]):
            raise ValueError(
                f"{self.name}: weights are not positive at the reference "
                f"temperature {lat_ref_temperature:.6g} — lattice construction "
                "is inconsistent."
            )
        lo = idx0
        while lo > 0 and bool(positive[lo - 1]):
            lo -= 1
        hi = idx0
        while hi < TEMPERATURE_SCAN_SAMPLES - 1 and bool(positive[hi + 1]):
            hi += 1
        return float(ts[lo]), float(ts[hi])

    @property
    def grad_abscissae(self) -> Tensor:
        """
        The Hermite abscissae for Grad moment and reconstruction operations.

        They are the integer streaming `links` when present and unshifted. Otherwise
        they are the float abscissae with the global shifts removed.
        """
        links = self.links
        if links is not None:
            return self.numeric.tensor(links)
        if self.is_shifted:
            return self.velocities - self.shifts
        return self.velocities

    def peculiar_velocities(
        self,
        bulk_velocity: Tensor,
        temperature: Tensor,
        *,
        grad_abscissae: bool = False,
    ) -> Tensor:
        """
        Return the peculiar velocities of the links in a frame.

        The velocity of link ``q`` is ``sqrt(T / T_L) c_q + u`` (finite-volume solver, equation 3). Here
        ``u`` is the bulk velocity and ``T`` is the temperature.

        Args:
            bulk_velocity: The bulk velocity ``u``, shape ``(B, D, *spatial)``.
            temperature: The temperature ``T``, shape ``(B, 1, *spatial)``.
            grad_abscissae: If true, take the links from `grad_abscissae` and not from
                the shifted `velocities`.

        Returns:
            The velocities, shape ``(B, Q, D, *spatial)``.
        """
        c = self.grad_abscissae if grad_abscissae else self.velocities
        scale = torch.sqrt(
            self.numeric.clamp_floor(temperature) / self.reference_temperature
        )
        spatial_rank = bulk_velocity.ndim - 2
        c_view = c.reshape(1, c.shape[0], c.shape[1], *([1] * spatial_rank))
        return scale.unsqueeze(2) * c_view + bulk_velocity.unsqueeze(1)

    def peculiar_frame(self, velocity: Tensor) -> tuple[Tensor, Tensor]:
        """
        Return the link velocities and a velocity relative to the lattice shift.

        A kernel written for the integer links, such as a Guo or mass source or an
        equilibrium, is evaluated here, where ``sum_i w_i c_i = 0``. In the lab frame
        the same expression puts ``S . F / c_s^2`` into the mass. Both frames agree on
        an unshifted lattice.

        Args:
            velocity: The velocity, shape ``(B, D, *spatial)``.

        Returns:
            A tuple of two elements. The first is the link velocities, shape ``(Q, D)``.
            The second is *velocity* minus the lattice shift.
        """
        shift = self.shifts.to(velocity)
        spatial_ones = [1] * (velocity.ndim - 2)
        return self.grad_abscissae.to(velocity), velocity - shift.view(
            1, -1, *spatial_ones
        )

    @property
    def reference_sound_speed(self) -> float:
        """
        The geometric lattice sound speed, ``sqrt(reference_temperature)``.

        For standard sets with ``T_L = 1/3`` it is ``1/sqrt(3)``. It is the design speed
        of the discrete velocities and of the equilibrium weights. It is not the
        thermodynamic sound speed ``sqrt(gamma R T)`` of the fluid.
        """
        return math.sqrt(self.reference_temperature)

    @functools.cached_property
    def has_diagonal_third_moment_anomaly(self) -> bool:
        """
        Whether ``c_a^3 = c_a`` on every node, as on D1Q3, D2Q9 and D3Q27.

        The diagonal third moment of any population on such a set is its momentum,
        ``sum_i c_ia^3 f_i = sum_i c_ia f_i``. No equilibrium on it can carry the
        ``3 p u_a + rho u_a^3`` of the Maxwellian there ([@Saadat2021, Eq. 27]).
        """
        return all(c**3 == c for node in self.spec.nodes for c in node)

    @functools.cached_property
    def is_three_point_product(self) -> bool:
        """
        Whether the links are exactly the product of ``{-1, 0, 1}`` over the axes.

        This holds for D1Q3, D2Q9 and D3Q27. The set then has ``3^D`` integer links, one
        for each combination. The per-axis product forms, the extended equilibrium and
        the shallow-water one, are built from one three-node factor per axis. They stand
        on such a set and on no other.
        """
        if self.links is None:
            return False
        links = {tuple(row) for row in self.links.tolist()}
        return len(links) == self.Q and links == set(
            itertools.product((-1, 0, 1), repeat=self.D)
        )

    @property
    def integer_links(self) -> Tensor:
        """The `links`, or an error when the links are not integer."""
        if self.links is None:
            raise ValueError(
                f"the velocity set {self.name} has no integer links, so exact "
                "streaming and link-based boundaries cannot use it"
            )
        return self.links

    def direction_label(self, q: int, *, include_index: bool = True) -> str:
        """
        Return a plot label for direction ``q``.

        Examples are ``q3 (+1,+0)`` and ``q0 rest``.

        Args:
            q: The index of the direction, from 0 to ``Q - 1``.
            include_index: If true, the label starts with ``q<index>``.

        Returns:
            The label.

        Raises:
            IndexError: If *q* is outside ``0..Q-1``.
        """
        if not 0 <= q < self.Q:
            raise IndexError(f"direction index {q} out of range for Q={self.Q}")
        links = self.links if self.links is not None else self.velocities
        components = [round(v) for v in links[q].tolist()]
        name = (
            "rest" if not any(components) else ",".join(f"{c:+d}" for c in components)
        )
        if not include_index:
            return name
        if name == "rest":
            return f"q{q} rest"
        if self.D == 1:
            return f"q{q} {name}"
        return f"q{q} ({name})"

    def direction_labels(
        self,
        indices: list[int] | tuple[int, ...] | None = None,
        *,
        include_index: bool = True,
    ) -> list[str]:
        """
        Return the labels of a subset of directions.

        Args:
            indices: The directions to label. `None` labels all directions ``0..Q-1``.
            include_index: If true, each label starts with ``q<index>``.

        Returns:
            One label for each direction in *indices*.
        """
        if indices is None:
            indices = list(range(self.Q))
        return [self.direction_label(q, include_index=include_index) for q in indices]


def require_lattice(
    lattice: Lattice,
    *,
    spatial_dim: int | None = None,
    exact_dim: bool = False,
    min_hermite_order: int | None = None,
    exact_streaming: bool = False,
) -> None:
    """
    Check a solver-agnostic physics contract against the capabilities of a lattice.

    Args:
        lattice: The built velocity set.
        spatial_dim: The spatial dimension of the mesh and the physics. If set, the
            check requires ``lattice.D >= spatial_dim`` unless *exact_dim* is true.
        exact_dim: If true and *spatial_dim* is set, require
            ``lattice.D == spatial_dim``, as a typical LBM does. If false, a lattice
            with more dimensions is allowed. Its transverse axes stay unused, as for 1D
            on D2Q16.
        min_hermite_order: The least ``lattice.hermite_order`` that the check accepts.
        exact_streaming: If true, require integer ``links`` for LBM streaming.

    Raises:
        ValueError: If the lattice does not meet a requirement.
    """
    name = lattice.name
    if spatial_dim is not None:
        dim = spatial_dim
        lat_d = lattice.D
        if exact_dim:
            if lat_d != dim:
                raise ValueError(
                    f"Lattice {name} has D={lat_d} but spatial_dim={dim} "
                    f"(need exact match)"
                )
        elif lat_d < dim:
            raise ValueError(
                f"Lattice {name} has D={lat_d} but spatial_dim={dim} "
                f"(need lattice.D >= spatial_dim)"
            )

    if min_hermite_order is not None and lattice.hermite_order < min_hermite_order:
        raise ValueError(
            f"Lattice {name} has hermite_order={lattice.hermite_order}; "
            f"need >= {min_hermite_order}"
        )

    if exact_streaming and lattice.links is None:
        raise ValueError(
            f"Lattice {name} has no integer links, which exact streaming requires"
        )


def get_velocity_set(lattice_config: LatticeConfig) -> VelocitySet:
    """
    Return the velocity set that a `LatticeConfig` names, without building tensors.

    The context builder reads the dimension and the reference temperature from it. It is
    also what `get_lattice` builds.

    Args:
        lattice_config: The lattice block of the config.

    Returns:
        The velocity set.
    """
    return velocity_set(lattice_config.type, lattice_config.reference_temperature)


def get_lattice(
    lattice_config: LatticeConfig,
    numeric: Numeric,
    *,
    logger: NeurdeProcessLog,
) -> Lattice:
    """
    Build a `Lattice` from a `LatticeConfig`.

    ``lattice_config.type`` names the set, such as ``D2Q9``, ``D2Q16`` or ``D3Q27``. The
    shifts and the kind of weights apply to it. `KineticSolver` calls this function for
    the set that a run steps on.

    Args:
        lattice_config: The lattice block of the config.
        numeric: The precision and device of the run.
        logger: The logger that records the build at debug level.

    Returns:
        The lattice.
    """
    lattice = Lattice(
        get_velocity_set(lattice_config),
        numeric,
        use_static_weights=lattice_config.use_static_weights,
        shifts=lattice_config.shifts,
    )

    logger.debug(
        f"Built {lattice.name} lattice with shifts {lattice.shifts.cpu().numpy()}"
    )

    return lattice
