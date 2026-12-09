# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The Hermite basis on a product lattice, and what the Grad machinery computes with it.

The file holds the multi-index exponents, the raw moments and the per-axis Hermite
polynomials. It holds their design matrix (:class:`GradTables`), the separable cascade
that turns raw moments into Hermite coefficients [@Kallikounis2022, Eqs. 19-22], and the
tensor-product reconstruction of populations from coefficients [@Kallikounis2022, Eq. 16].

None of it picks a closure. :mod:`~neurde.kinetic.polynomials.hermite.grad` chooses the
moments that a Grad expansion preserves and builds the frame transform from these
pieces. :mod:`~neurde.kinetic.polynomials.hermite.wall` builds its reconstruction from
them too.

The moments, the cascade and the reconstruction run as ``torch.compile`` graphs when
compile is on. Three caches hold the graphs, one for each exponent table or cascade key,
and ``compiled_exponent_kernel`` fills them. The graphs cover the kernels of [@Kallikounis2022, Sec. II C].
The candidate step of [@Kallikounis2022, Sec. III B 4] stays eager, and the face PC loop and the
diagnostics remain outside the graph. The tests import the caches to clear them.

References:
    - [@Kallikounis2022]: The moment cascade, the reconstruction and the kernels that the
      graphs cover.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from itertools import product

import torch

from neurde.kinetic.contracts import NodeFrame
from neurde.lattice.lattice import Lattice
from neurde.utils.compile import cached_compiled, compile_enabled
from neurde.utils.layout import (
    pack_channel_spatial,
    pack_trailing_q,
    unpack_trailing_q,
    validate_velocity_field_axes,
)

from .kernels.reconstruct_engine import (
    hermite_design_matrix,
    moments_field_axes,
    tensor_product_hermite_reconstruct_trailing_q,
)

Tensor = torch.Tensor
ExponentTable = tuple[tuple[int, ...], ...]
GradCascadeKey = tuple[int, int, float]

moments_cache: dict[ExponentTable, Callable[..., Tensor]] = {}
"""The compiled moment kernels, by exponent table."""
hermite_reconstruct_cache: dict[ExponentTable, Callable[..., Tensor]] = {}
"""The compiled Hermite reconstruction kernels, by exponent table."""
grad_cascade_cache: dict[GradCascadeKey, Callable[..., Tensor]] = {}
"""The compiled Grad cascades, by max order, velocity dimension and floor."""


def compiled_exponent_kernel(
    cache: dict[ExponentTable, Callable[..., Tensor]],
    exponents: Sequence[tuple[int, ...]],
    kernel: Callable[[ExponentTable], Callable[..., Tensor]],
) -> Callable[..., Tensor]:
    """
    Return the ``torch.compile`` of a kernel for an exponent table, cached.

    Args:
        cache: The cache that holds the compiled kernels by exponent table.
        exponents: The exponent table. It is the key of the cache.
        kernel: A function that takes the table and returns the function of tensors to
            compile, with the table closed over.

    Returns:
        The compiled function of tensors.
    """
    key = tuple(tuple(row) for row in exponents)
    return cached_compiled(cache, key, lambda: kernel(key))


def moment_exponents(
    velocity_dim: int,
    max_order: int,
) -> tuple[tuple[int, ...], ...]:
    """
    Return the multi-index monomial exponents in the Grad and Hermite order of Neurde.

    The exponents are all those with ``sum(e) <= max_order``. They are grouped by
    increasing total degree and, within a degree, in descending order of the first
    component.

    Args:
        velocity_dim: The number of velocity components ``D``.
        max_order: The highest total degree.

    Returns:
        One tuple of ``D`` powers for each exponent.

    Raises:
        ValueError: If ``velocity_dim`` is below 1 or ``max_order`` is negative.
    """
    if velocity_dim < 1:
        raise ValueError("velocity_dim must be positive.")
    if max_order < 0:
        raise ValueError("max_order must be non-negative.")

    def _compositions(total: int, dim: int) -> tuple[tuple[int, ...], ...]:
        if dim == 1:
            return ((total,),)
        out = []
        for first in range(total, -1, -1):
            for rest in _compositions(total - first, dim - 1):
                out.append((first, *rest))
        return tuple(out)

    return tuple(
        exponent
        for total in range(max_order + 1)
        for exponent in _compositions(total, velocity_dim)
    )


# ──────────────────────────────────────────────
#  Dimension-generic moment core
# ──────────────────────────────────────────────


def moments(
    populations: Tensor,
    v: Tensor,
    exponents: Sequence[tuple[int, ...]],
) -> Tensor:
    """
    Compute the raw moments of live populations for a table of exponents.

    The function calls
    :func:`~neurde.kinetic.polynomials.hermite.kernels.reconstruct_engine.moments_field_axes`
    when compile is off. Otherwise it calls a cached ``torch.compile`` graph of the
    table.

    Args:
        populations: The populations, of shape ``(B, Q, *spatial)``.
        v: The node velocities, of shape ``(B, Q, D, *spatial)``.
        exponents: The multi-index exponents of the moments.

    Returns:
        The moments, of shape ``(B, K, *spatial)``, in the order of ``exponents``.
    """
    if not compile_enabled():
        return moments_field_axes(populations, v, exponents)

    def kernel(key: tuple[tuple[int, ...], ...]) -> Callable[[Tensor, Tensor], Tensor]:
        return lambda p, v_: moments_field_axes(p, v_, key)

    return compiled_exponent_kernel(moments_cache, exponents, kernel)(populations, v)


def _moments_dict(
    populations: Tensor,
    v: Tensor,
    exponents: Sequence[tuple[int, ...]],
) -> dict[tuple[int, ...], Tensor]:
    """``moments`` as ``{exponent: (B, *spatial)}`` mapping."""
    vec = moments(populations, v, exponents)
    return {exponent: vec[:, i] for i, exponent in enumerate(exponents)}


# ──────────────────────────────────────────────
#  Dimension-generic Grad / Hermite primitives
# ──────────────────────────────────────────────


def _grad_recurrence_1d(
    moments: Sequence[Tensor],
    velocity: Tensor,
    temperature: Tensor,
    sa: Tensor,
    alpha: Tensor,
) -> list[Tensor]:
    """
    Solve the Grad and Hermite coefficient recurrence along one axis.

    The recurrence is that of [@Kallikounis2022, Eqs. 19-22], to order ``len(moments) - 1``. It is
    the one dimension-independent form of the per-axis Grad solve. It backs every
    per-axis sweep of :func:`hermite_coeffs_from_raw_moments`: the y and x cascade of
    the f and g transforms on the product lattice. The function forms only as many
    coefficients as it has moments. The triangular truncation of the 2D product-lattice
    cascade is therefore exact, with no placeholder arithmetic.

    Args:
        moments: The destination-frame physical moments ``[M_0, M_1, ...]`` along one
            axis.
        velocity: The destination velocity ``u`` along that axis.
        temperature: The destination temperature ``T = T_dst``.
        sa: ``sqrt(alpha)``.
        alpha: ``clamp(T_dst / T_L)``.

    Returns:
        The coefficients ``[a_0, ...]``, as many as ``moments``.

    Raises:
        ValueError: If ``moments`` has fewer than 1 or more than 4 entries.
    """
    n = len(moments)
    if not 1 <= n <= 4:
        raise ValueError("Grad recurrence implemented for order 0..3 (D2Q16).")
    a = [moments[0]]
    if n > 1:
        a.append((moments[1] - velocity * a[0]) / sa)
    if n > 2:
        a.append(
            (
                moments[2]
                - (temperature + velocity**2) * a[0]
                - 2.0 * sa * velocity * a[1]
            )
            / alpha
        )
    if n > 3:
        a.append(
            (
                moments[3]
                - (3.0 * temperature * velocity + velocity**3) * a[0]
                - (3.0 * temperature * sa + 3.0 * sa * velocity**2) * a[1]
                - 3.0 * alpha * velocity * a[2]
            )
            / (alpha * sa)
        )
    return a


class GradTables:
    """
    The constants of a Grad expansion on one velocity set, in one working precision.

    The constants are the abscissae, the weights, the reference temperature and what is
    a function of them alone: the per-axis Hermite bases, their ``(K, Q)`` design matrix
    and the heat-flux bound. None of it depends on the populations or on the frame. A
    transform asks for it by :func:`grad_tables` and does not rebuild it for each call.
    Each rebuild is a handful of tiny kernels, and the frame transform runs hundreds of
    times a step.

    Args:
        lattice: The velocity set.
        grad_abscissae: Whether to take the Grad abscissae of the lattice. If false, the
            velocities of the lattice are the abscissae.
        dtype: The working precision.

    Attributes:
        c: The abscissae, of shape ``(Q, D)``.
        w: The static weights of the nodes, of shape ``(Q,)``.
        TL: The reference temperature of the lattice, as a scalar tensor.
    """

    def __init__(
        self, lattice: Lattice, *, grad_abscissae: bool, dtype: torch.dtype
    ) -> None:
        c = lattice.grad_abscissae if grad_abscissae else lattice.velocities
        self.c: Tensor = c.to(dtype=dtype)
        self.w: Tensor = lattice.static_weights.to(dtype=dtype)
        self.TL: Tensor = self.c.new_tensor(lattice.reference_temperature)
        self._bases: dict[int, tuple[list[Tensor], ...]] = {}
        self._designs: dict[tuple[tuple[int, ...], ...], Tensor] = {}

    def bases(self, order: int) -> tuple[list[Tensor], ...]:
        """
        Return the per-axis Hermite bases of the abscissae to an order.

        The result is cached for each order.

        Args:
            order: The highest Hermite order.

        Returns:
            The output of :func:`hermite_basis`.
        """
        found = self._bases.get(order)
        if found is None:
            found = self._bases[order] = hermite_basis(self.c, self.TL, order)
        return found

    def design(self, order: int, exponent_order: tuple[tuple[int, ...], ...]) -> Tensor:
        """
        Return the design matrix of a table of exponents on the bases of an order.

        The result is cached for each table.

        Args:
            order: The highest Hermite order of the bases.
            exponent_order: The multi-index exponent of each row.

        Returns:
            The matrix, of shape ``(K, Q)``.
        """
        found = self._designs.get(exponent_order)
        if found is None:
            found = self._designs[exponent_order] = hermite_design_matrix(
                self.bases(order), exponent_order
            )
        return found


def grad_tables(
    lattice: Lattice, *, grad_abscissae: bool, dtype: torch.dtype
) -> GradTables:
    """
    Return the :class:`GradTables` of a lattice in a dtype, built on first use.

    The lattice caches the tables by ``(grad_abscissae, dtype)``.

    Args:
        lattice: The velocity set.
        grad_abscissae: Whether the tables use the Grad abscissae of the lattice.
        dtype: The working precision.

    Returns:
        The tables.
    """
    key = (grad_abscissae, dtype)
    tables = lattice.grad_table_cache.get(key)
    if tables is None:
        tables = lattice.grad_table_cache[key] = GradTables(
            lattice, grad_abscissae=grad_abscissae, dtype=dtype
        )
    return tables


def moments_from_frame(
    populations: Tensor,
    lattice: Lattice,
    frame: NodeFrame,
    exponents: Sequence[tuple[int, ...]],
    *,
    grad_abscissae: bool = False,
) -> dict[tuple[int, ...], Tensor]:
    """
    Compute the raw moments of live populations in a frame.

    Args:
        populations: The populations, of shape ``(B, Q, *spatial)``.
        lattice: The velocity set.
        frame: The frame that the populations live in.
        exponents: The multi-index exponents of the moments.
        grad_abscissae: Whether the nodes come from the Grad abscissae of the lattice.

    Returns:
        The moment of each exponent, of shape ``(B, *spatial)``.
    """
    validate_velocity_field_axes(
        frame.velocity, velocity_dim=lattice.velocities.shape[-1]
    )
    return _moments_dict(
        populations,
        lattice.peculiar_velocities(
            frame.velocity, frame.temperature, grad_abscissae=grad_abscissae
        ),
        exponents,
    )


def moments_from_velocities(
    populations: Tensor,
    v: Tensor,
    exponents: Sequence[tuple[int, ...]],
) -> dict[tuple[int, ...], Tensor]:
    """
    Compute the raw moments of live populations from explicit node velocities.

    Args:
        populations: The populations, of shape ``(B, Q, *spatial)``.
        v: The node velocities, of shape ``(B, Q, D, *spatial)``.
        exponents: The multi-index exponents of the moments.

    Returns:
        The moment of each exponent, of shape ``(B, *spatial)``.
    """
    return _moments_dict(populations, v, exponents)


def maxwellian_raw_moments(
    amount: Tensor,
    velocity: Tensor,
    temperature: Tensor,
    exponents: Sequence[tuple[int, ...]],
) -> dict[tuple[int, ...], Tensor]:
    """
    Compute the raw moments ``amount * <v^e>`` of a Maxwellian.

    The Maxwellian has a mean velocity and a temperature, the variance along each axis.
    The moments are in the lab frame: those of the distribution that a cell at
    equilibrium holds. The axes are independent. Along one axis the moments of a
    Gaussian follow ``m_{k+1} = u m_k + k T m_{k-1}``.

    Args:
        amount: The zeroth moment, of shape ``(B, 1, *spatial)``.
        velocity: The mean velocity, of shape ``(B, D, *spatial)``.
        temperature: The temperature, of shape ``(B, 1, *spatial)``.
        exponents: The multi-index exponents of the moments.

    Returns:
        The moment of each exponent, of shape ``(B, *spatial)``.
    """
    mass, thermal = amount[:, 0], temperature[:, 0]
    top = max(max(exponent) for exponent in exponents)
    along: list[list[Tensor]] = []
    for axis in range(len(exponents[0])):
        u = velocity[:, axis]
        powers = [torch.ones_like(u), u]
        for k in range(1, top):
            powers.append(u * powers[k] + k * thermal * powers[k - 1])
        along.append(powers)
    out: dict[tuple[int, ...], Tensor] = {}
    for exponent in exponents:
        value = mass
        for axis, power in enumerate(exponent):
            value = value * along[axis][power]
        out[exponent] = value
    return out


def _grad_cascade_dense_impl(
    moment_tensor: Tensor,
    u_dst: Tensor,
    T_dst: Tensor,
    TL: Tensor,
    max_order: int,
    *,
    floor: float,
) -> Tensor:
    """
    Turn a raw-moment tensor into a Hermite-coefficient tensor by the Grad cascade.

    The cascade is separable, vectorized and scalable in dimension. The per-axis 1D Grad
    recurrence [@Kallikounis2022, Eqs. 19-22] acts on all rows of an axis at once: the sweep axis
    moves last and the recursion runs over slices. The work is ``D`` tensor sweeps, and
    not ``O(D * K^D)`` Python and dict iterations of a per-row cascade. The recurrence
    is sequential in order but elementwise over every other axis and cell, so each entry
    gets the arithmetic of the per-row form.

    Args:
        moment_tensor: The raw moments, of shape ``(..., (K,)*D)`` with
            ``K = max_order + 1``.
        u_dst: The destination velocity, of shape ``(..., D)``.
        T_dst: The destination temperature, of the leading shape of ``u_dst``.
        TL: The reference temperature of the lattice.
        max_order: The highest order of the cascade.
        floor: The lower bound of ``T_dst / TL``.

    Returns:
        The coefficient tensor, of the shape of ``moment_tensor``.
    """
    velocity_dim = u_dst.shape[-1]
    n_moment = max_order + 1
    alpha = torch.clamp(T_dst / TL, min=floor)
    sa = torch.sqrt(alpha)
    extra = (1,) * (velocity_dim - 1)  # broadcast u/T over the other moment axes
    current = moment_tensor
    for axis in reversed(range(velocity_dim)):
        u_axis = u_dst[..., axis].reshape(*T_dst.shape, *extra)
        Tb = T_dst.reshape(*T_dst.shape, *extra)
        cur = current.movedim(axis - velocity_dim, -1)  # sweep axis -> last
        slices = [cur[..., i] for i in range(n_moment)]
        coeff_slices = _grad_recurrence_1d(
            slices,
            u_axis,
            Tb,
            sa.reshape(*sa.shape, *extra),
            alpha.reshape(*alpha.shape, *extra),
        )
        current = torch.stack(list(coeff_slices), dim=-1).movedim(
            -1, axis - velocity_dim
        )
    return current


def _grad_cascade_dense(
    moment_tensor: Tensor,
    u_dst: Tensor,
    T_dst: Tensor,
    TL: Tensor,
    max_order: int,
    *,
    floor: float,
) -> Tensor:
    if not compile_enabled():
        return _grad_cascade_dense_impl(
            moment_tensor,
            u_dst,
            T_dst,
            TL,
            max_order,
            floor=floor,
        )
    frozen_max_order = max_order
    frozen_floor = floor

    def _run(
        moment_tensor_in: Tensor,
        u_dst_in: Tensor,
        T_dst_in: Tensor,
        TL_in: Tensor,
    ) -> Tensor:
        return _grad_cascade_dense_impl(
            moment_tensor_in,
            u_dst_in,
            T_dst_in,
            TL_in,
            frozen_max_order,
            floor=frozen_floor,
        )

    key = (frozen_max_order, u_dst.shape[-1], frozen_floor)
    return cached_compiled(grad_cascade_cache, key, lambda: _run)(
        moment_tensor, u_dst, T_dst, TL
    )


def hermite_coeffs_from_raw_moments(
    moments: dict[tuple[int, ...], Tensor],
    u_dst: Tensor,
    T_dst: Tensor,
    TL: Tensor,
    exponents: Sequence[tuple[int, ...]],
    *,
    max_order: int,
    floor: float,
) -> dict[tuple[int, ...], Tensor]:
    """
    Convert raw moments by multi-index to triangular Hermite coefficients.

    The function scatters the measured moments into a dense ``(..., (K,)*D)`` tensor,
    with the high-order entries zero-padded. It runs the vectorized cascade. It returns
    the requested coefficients in the emission order of the cascade. A coefficient of
    total order ``t`` depends only on moments of total order ``<= t``. The triangular
    entries therefore do not depend on the padding, and a zero-padded entry never enters
    a returned value.

    Args:
        moments: The raw moment of each exponent, of shape ``(B, *spatial)``.
        u_dst: The destination velocity, in the cascade layout ``(B, *spatial, D)``.
        T_dst: The destination temperature, in the cascade layout ``(B, *spatial)``.
        TL: The reference temperature of the lattice.
        exponents: The multi-index exponents of the triangular set.
        max_order: The highest total order.
        floor: The lower bound of ``T_dst / TL``.

    Returns:
        The coefficient of each exponent, of shape ``(B, *spatial)``. The keys are in
        the order of their powers on the other axes and then of the power on axis 0.

    Raises:
        ValueError: If ``exponents`` is empty.
    """
    if not exponents:
        raise ValueError("exponents must not be empty.")
    velocity_dim = len(exponents[0])
    n_moment = max_order + 1
    sample = moments[exponents[0]]
    # The dense (K,)*D tensor in row-major order, the moments the contract does not
    # preserve zero: one stack rather than a zero fill and a write per moment.
    zero = torch.zeros_like(sample)
    preserved = {e: moments[e] for e in exponents}
    moment_tensor = torch.stack(
        [preserved.get(e, zero) for e in product(range(n_moment), repeat=velocity_dim)],
        dim=-1,
    ).reshape(*sample.shape, *([n_moment] * velocity_dim))
    coeffs = _grad_cascade_dense(
        moment_tensor,
        u_dst,
        T_dst,
        TL,
        max_order,
        floor=floor,
    )
    # Cascade emission order (other axes outer via product, axis 0 innermost) is
    # exactly the exponents sorted by (other powers, then axis-0 power).
    ordered = sorted(exponents, key=lambda e: (*e[1:], e[0]))
    return {exponent: coeffs[(..., *exponent)] for exponent in ordered}


def hermite_polynomials(x: torch.Tensor, degree: int) -> list[torch.Tensor]:
    """
    Evaluate the probabilists' Hermite polynomials ``He_0(x), ..., He_degree(x)``.

    The recurrence is ``He_{k+1} = x He_k - k He_{k-1}``.

    Args:
        x: The points to evaluate at.
        degree: The highest degree.

    Returns:
        The polynomials, a list of ``degree + 1`` tensors of the shape of ``x``.
    """
    out = [torch.ones_like(x), x]
    for k in range(1, degree):
        out.append(x * out[k] - k * out[k - 1])
    return out[: degree + 1]


def hermite_basis(c: Tensor, TL: Tensor, order: int) -> tuple[list[Tensor], ...]:
    """
    Build the per-axis Hermite bases for the abscissae of a product lattice.

    The factors are those of [@Kallikounis2022, Eq. 16]:
    ``H_k(c) = He_k(c / sqrt(T_L)) / (k! T_L^{k/2})``. Here ``He_k`` is the
    probabilists' Hermite polynomial. Then ``H_1 = c / T_L`` and
    ``H_2 = (c^2 - T_L) / (2 T_L^2)``.

    Args:
        c: The lattice or Grad abscissae, of shape ``(Q, D)``.
        TL: The reference temperature of the lattice.
        order: The highest Hermite order.

    Returns:
        ``D`` lists, one for each axis. Each holds ``[H_0(c_d), ..., H_order(c_d)]``.
    """
    return tuple(
        [
            h / (math.factorial(k) * TL ** (k / 2))
            for k, h in enumerate(hermite_polynomials(c[..., axis] / TL**0.5, order))
        ]
        for axis in range(c.shape[-1])
    )


def tensor_product_hermite_reconstruct(
    coeffs: dict[tuple[int, ...], Tensor],
    bases: Sequence[Sequence[Tensor]],
    out: Tensor,
    *,
    design: Tensor | None = None,
) -> Tensor:
    """
    Reconstruct f and g populations from triangular tensor-product Hermite coefficients.

    The function works on the live layout. It packs to trailing Q, runs the eager kernel
    or a cached per-table ``torch.compile`` graph, and unpacks ``Q`` back to the channel
    axis.

    Args:
        coeffs: The coefficient of each exponent, of shape ``(B, *spatial)``.
        bases: The per-axis Hermite bases.
        out: The populations to add the reconstruction to, of shape
            ``(B, Q, *spatial)``.
        design: The design matrix of ``bases``, in the order of ``coeffs`` (see
            :func:`~neurde.kinetic.polynomials.hermite.kernels.reconstruct_engine.hermite_design_matrix`).
            A caller that holds it passes it. The eager path otherwise builds it for
            each call.

    Returns:
        The populations, of shape ``(B, Q, *spatial)``.
    """
    exponent_order = tuple(coeffs.keys())
    out_tq = pack_trailing_q(out)
    if not compile_enabled():
        result_tq = tensor_product_hermite_reconstruct_trailing_q(
            coeffs,
            bases,
            out_tq,
            exponent_order=exponent_order,
            design=design,
        )
        return unpack_trailing_q(result_tq, layout="populations")

    def kernel(
        key: tuple[tuple[int, ...], ...],
    ) -> Callable[[Tensor, tuple[tuple[Tensor, ...], ...], Tensor], Tensor]:
        return lambda stack, bases_, out_: (
            tensor_product_hermite_reconstruct_trailing_q(
                stack, bases_, out_, exponent_order=key
            )
        )

    fn = compiled_exponent_kernel(hermite_reconstruct_cache, exponent_order, kernel)
    coeff_stack = torch.stack(
        [coeffs[exponent] for exponent in exponent_order],
        dim=-1,
    )
    bases_tuple = tuple(tuple(axis_bases) for axis_bases in bases)
    result_tq = fn(coeff_stack, bases_tuple, out_tq)
    return unpack_trailing_q(result_tq, layout="populations")


def bulk_velocity_temperature_for_grad_cascade(
    u: Tensor, T: Tensor
) -> tuple[Tensor, Tensor]:
    """
    Map the live velocity and temperature to the convention of the Grad cascade.

    Args:
        u: The velocity, of shape ``(B, D, *spatial)``.
        T: The temperature, of shape ``(B, 1, *spatial)``.

    Returns:
        The velocity of shape ``(B, *spatial, D)`` and the temperature of shape
        ``(B, *spatial)``.
    """
    return pack_channel_spatial(u), T[:, 0]
