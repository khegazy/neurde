# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The eddy-viscosity closures of the resolved velocity gradient, in the solver's units.

The viscosity is ``nu_t = (C dx)^2 D(g)``. ``g_ij = d_j u_i`` is the velocity gradient. ``D`` is a
frequency that the model defines. ``dx`` is the filter width of the cell *spacings*, with ``1`` on
the lattice. A solver folds the viscosity into a relaxation time as ``tau_sgs = nu_t / theta``,
with ``theta`` the variance of the nodes. [@Malaspinas2012, Sec. 5.2] shows that any
eddy viscosity of the filtered stress takes this form for one isothermal population. The gradient
is the periodic central difference, so a closure of this kind takes a periodic domain.

The models differ in ``D``. It is an invariant of ``g`` that vanishes where no subgrid activity is
expected, such as a laminar shear or a wall. The strain rate of Smagorinsky does not vanish there
([@Nicoud1999; @Vreman2004; @Nicoud2011]). :func:`dynamic_constant` finds the
constant from the flow [@Rozema2022].

The file is separate because the LBM eddy closures and the finite-volume solver ``AddedViscosity`` both import it.
``neurde.subgrid`` sits below both solver families, so the closures exist once for the lattice step
and the finite-volume step.

The gradient closures register by name with :func:`register_gradient_operator`, and a
plugin adds its own the same way. A case names one as the ``type`` of its eddy closure.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass
from functools import reduce
from math import prod
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from neurde.config.components.subgrid import DYNAMIC_CLOSURES, EddyConfig
from neurde.config.plugins import load_external_plugins
from neurde.utils.differences import jacobian
from neurde.utils.matrix_field import deviatoric, frobenius_norm
from neurde.utils.tensor import dtype_tiny

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric


type Matrix = tuple[tuple[Tensor, ...], ...]
"""
A ``D x D`` tensor field as its entries, each of shape ``(B, *spatial)``.

The invariants of a velocity gradient are sums of a few products of the entries. That is one
pointwise kernel. A sum over the two small axes of a stacked ``(B, D, D, *spatial)`` tensor is a
reduction.
"""

SPATIAL_DIMENSIONS = 3
"""The dimension of the flow that WALE and sigma are stated for."""

TEST_FILTER_RATIO = 2.0
"""The ratio ``alpha`` of the test-filter width to the grid-filter width."""


def entries(tensor: Tensor) -> Matrix:
    """
    Split a tensor into its entries.

    Args:
        tensor: A tensor of shape ``(B, D, D, *spatial)``.

    Returns:
        The ``D x D`` entries, each of shape ``(B, *spatial)``.
    """
    return tuple(tuple(row.unbind(1)) for row in tensor.unbind(1))


def total(terms: Iterable[Tensor]) -> Tensor:
    """
    Add tensors.

    Args:
        terms: The tensors to add, all of one shape. There must be at least one.

    Returns:
        The sum of the *terms*.
    """
    return reduce(operator.add, terms)


def product(a: Matrix, b: Matrix) -> Matrix:
    """
    Multiply two matrix fields entry by entry, as ``(a b)_ij = a_ik b_kj``.

    Args:
        a: The left factor.
        b: The right factor, of the same size as *a*.

    Returns:
        The product, with entries of shape ``(B, *spatial)``.
    """
    n = len(a)
    return tuple(
        tuple(total(a[i][k] * b[k][j] for k in range(n)) for j in range(n))
        for i in range(n)
    )


def gram(a: Matrix) -> Matrix:
    """
    Return the Gram matrix ``(a^T a)_ij = a_ki a_kj`` of a matrix field.

    Args:
        a: The matrix field.

    Returns:
        The Gram matrix, with entries of shape ``(B, *spatial)``.
    """
    n = len(a)
    return tuple(
        tuple(total(a[k][i] * a[k][j] for k in range(n)) for j in range(n))
        for i in range(n)
    )


def trace(a: Matrix) -> Tensor:
    """
    Return the trace of a matrix field.

    Args:
        a: The matrix field.

    Returns:
        The sum of the diagonal entries, shape ``(B, *spatial)``.
    """
    return total(a[i][i] for i in range(len(a)))


def norm_squared(a: Matrix) -> Tensor:
    """
    Return ``a_ij a_ij`` of a matrix field.

    Args:
        a: The matrix field.

    Returns:
        The sum of the squared entries, shape ``(B, *spatial)``.
    """
    return total(x * x for row in a for x in row)


def filter_width(spacings: Sequence[float]) -> float:
    """
    Return the filter width of cells of these *spacings*.

    The width is the side of the cube that has the volume of the cell. It is ``1`` for the unit
    cells of the lattice.

    Args:
        spacings: The cell width along each axis.

    Returns:
        The filter width, in the units of the *spacings*.
    """
    return prod(spacings) ** (1.0 / len(spacings))


def velocity_gradient(velocity: Tensor, spacings: Sequence[float]) -> Tensor:
    """
    Return the velocity gradient ``g[:, i, j] = d_j u_i`` of a velocity field.

    The gradient is the periodic central difference over the cell *spacings*.

    Args:
        velocity: The velocity, shape ``(B, D, *spatial)``.
        spacings: The cell width along each axis.

    Returns:
        The gradient, shape ``(B, D, D, *spatial)``.
    """
    return jacobian(velocity, periodic=(True,) * len(spacings), spacing=tuple(spacings))


type GradientFrequency = Callable[[Tensor, Numeric], Tensor]
"""
The function that returns the frequency ``D`` of a gradient closure.

It takes a velocity gradient of shape ``(B, D, D, *spatial)`` and the run's numeric. It
returns ``D`` of shape ``(B, 1, *spatial)``.
"""


@dataclass(frozen=True, slots=True)
class GradientOperator:
    """
    The frequency ``D`` of a gradient closure, and the flows it acts on.

    Args:
        frequency: The function that returns ``D``, shape ``(B, 1, *spatial)``, from a velocity
            gradient of shape ``(B, D, D, *spatial)`` and the run's numeric.
        dimensions: The dimensions of the flow for which ``D`` is not zero. ``None`` means any.
    """

    frequency: GradientFrequency
    dimensions: frozenset[int] | None = None


GRADIENT_OPERATORS: dict[str, GradientOperator] = {}
"""
The gradient closures that have a constant, by name.

``register_gradient_operator`` fills it. The name is the ``type`` of the eddy closure
that a case states.
"""


def register_gradient_operator(
    name: str, *, dimensions: Collection[int] | None = None
) -> Callable[[GradientFrequency], GradientFrequency]:
    """
    Register a gradient closure under *name*, with the flows it acts on.

    The returned decorator takes the function that computes the frequency ``D``. It accepts
    a second registration of the same function with the same *dimensions*. It raises a
    ``ValueError`` when another function or other dimensions are registered under *name*.
    It returns the function unchanged. A case names the closure by *name* as the ``type``
    of ``case.subgrid.eddy``, for the lattice step and the finite-volume step.

    Args:
        name: The registry key, the ``type`` of the eddy closure.
        dimensions: The dimensions of the flow for which ``D`` is not zero. ``None``
            means any.

    Returns:
        A function decorator that registers the function and returns it.
    """
    supported = None if dimensions is None else frozenset(dimensions)

    def decorator(frequency: GradientFrequency) -> GradientFrequency:
        registered = GradientOperator(frequency, supported)
        existing = GRADIENT_OPERATORS.get(name)
        if existing is not None and existing != registered:
            raise ValueError(
                f"Gradient operator {name!r} is already registered as {existing}; "
                f"cannot register {registered}."
            )
        GRADIENT_OPERATORS[name] = registered
        return frequency

    return decorator


def gradient_operator(name: str) -> GradientOperator:
    """
    Return the gradient closure registered under *name*.

    A name that is not registered is looked for among the plugins before it is refused.

    Args:
        name: The name of the closure, a key of ``GRADIENT_OPERATORS``.

    Returns:
        The frequency of the closure and the dimensions it acts on.

    Raises:
        ValueError: If no operator is registered under *name*. The message lists the
            registered names.
    """
    if name not in GRADIENT_OPERATORS:
        load_external_plugins()
    registered = GRADIENT_OPERATORS.get(name)
    if registered is None:
        raise ValueError(
            f"Unknown gradient operator {name!r}; the registered ones are "
            f"{sorted(GRADIENT_OPERATORS)}."
        )
    return registered


@register_gradient_operator("wale")
def wale_operator(gradient: Tensor, numeric: Numeric) -> Tensor:
    """
    Return the frequency ``D`` of WALE (wall-adapting local eddy viscosity).

    The definition is [@Nicoud1999]:
    ``D = (S^d_ij S^d_ij)^(3/2) / ((S_ij S_ij)^(5/2) + (S^d_ij S^d_ij)^(5/4))``.
    ``S_ij`` is the symmetric part of ``g``. ``S^d_ij = (g2_ij + g2_ji) / 2 - g2_kk delta_ij / 3``
    is the traceless symmetric part of ``g2_ij = g_ik g_kj``, the square of the velocity gradient.

    ``D`` vanishes in a pure shear (``g2 = 0``) and not in a solid rotation. It goes as ``y^3`` at
    a wall. The ``1/3`` is the three-dimensional trace. A flow in two dimensions is the
    three-dimensional flow whose third row and column of ``g`` are zero. So the missing diagonal
    entries of ``S^d`` (``-g2_kk / 3`` each) count too.

    Args:
        gradient: The velocity gradient, shape ``(B, D, D, *spatial)``.
        numeric: The run's numeric. It supplies the guard of the denominator.

    Returns:
        The frequency ``D``, shape ``(B, 1, *spatial)``.
    """
    g = entries(gradient)
    n = len(g)
    square = product(g, g)
    third = trace(square) / 3
    deviatoric_squared = (
        total(
            (0.5 * (square[i][j] + square[j][i]) - (third if i == j else 0.0)) ** 2
            for i in range(n)
            for j in range(n)
        )
        + (SPATIAL_DIMENSIONS - n) * third**2
    )
    rate_squared = total(
        (0.5 * (g[i][j] + g[j][i])) ** 2 for i in range(n) for j in range(n)
    )
    # the powers 3/2, 5/2 and 5/4 as roots: a fractional pow of a double is an exp and a log
    root = deviatoric_squared.sqrt()
    return (
        deviatoric_squared
        * root
        / numeric.clamp_eps(
            rate_squared**2 * rate_squared.sqrt() + deviatoric_squared * root.sqrt()
        )
    ).unsqueeze(1)


@register_gradient_operator("vreman")
def vreman_operator(gradient: Tensor, numeric: Numeric) -> Tensor:
    """
    Return the frequency ``D`` of the Vreman closure [@Vreman2004].

    ``D = sqrt(B / (g_ij g_ij))``. ``B = G11 G22 - G12^2 + G11 G33 - G13^2 + G22 G33 - G23^2`` is
    the second invariant of ``G_ij = g_ki g_kj``. ``G`` is positive semidefinite, so ``B >= 0``.
    ``D`` is zero where ``g_ij g_ij`` is zero.

    ``D`` vanishes in a pure shear and at a no-slip wall, and not in a solid rotation. For a flow
    in two dimensions ``B = det G = (det g)^2``.

    The constant is ``C_v^2 = 2.5 C_s^2``, the ``c = 2.5 C_s^2`` of the paper. ``C_v`` is 0.26 for
    a ``C_s`` of 0.17.

    Args:
        gradient: The velocity gradient, shape ``(B, D, D, *spatial)``.
        numeric: The run's numeric. It supplies the guard of the denominator.

    Returns:
        The frequency ``D``, shape ``(B, 1, *spatial)``.
    """
    metric = gram(entries(gradient))
    scale = trace(metric)
    second_invariant = 0.5 * (scale**2 - norm_squared(metric))
    return (
        (second_invariant.clamp_min(0.0) / numeric.clamp_eps(scale)).sqrt().unsqueeze(1)
    )


@register_gradient_operator("sigma", dimensions={SPATIAL_DIMENSIONS})
def sigma_operator(gradient: Tensor, numeric: Numeric) -> Tensor:
    """
    Return the frequency ``D`` of the sigma closure.

    The definition is [@Nicoud2011]:
    ``D = sigma_3 (sigma_1 - sigma_2) (sigma_2 - sigma_3) / sigma_1^2``. The ``sigma_i`` are the
    singular values of the velocity gradient, ``sigma_1 >= sigma_2 >= sigma_3 >= 0``.

    ``D`` vanishes whenever ``sigma_3`` does. That holds for any flow in two dimensions, or with
    two components, such as a pure shear or a solid rotation. It also vanishes when two singular
    values are equal, as in an axisymmetric or isotropic expansion or contraction. It goes as
    ``y^3`` at a wall. Such a flow has no subgrid activity to model, so the model takes nothing
    from it. A run in two dimensions refuses the model (:func:`require_dimension`).

    The singular values are the roots of the cubic characteristic equation of ``G = g^T g``. The
    function solves it in its trigonometric form for the matrix scaled to unit trace. So no guard
    acts on the size of the gradient, which is small in lattice units.

    The constant is ``C_sigma = 1.5`` of [@BayaToda2010]. The authors estimated it by matching the dissipation of the
    Smagorinsky model over random gradients. [@Pradhan2015] takes it into the LBM with
    ``tau_eff = tau + nu_t / theta``, as the other gradient closures do.

    Where the exact ``D`` is zero, the roundoff of the smallest eigenvalue under its root leaves
    ``sqrt(eps) |g|`` in its place. That is far below the viscosity of any flow that has the model
    act.

    Args:
        gradient: The velocity gradient, shape ``(B, 3, 3, *spatial)``.
        numeric: The run's numeric. It supplies the guard of the spread of the eigenvalues.

    Returns:
        The frequency ``D``, shape ``(B, 1, *spatial)``.
    """
    # ``D`` is ``sqrt(tr G)`` times a function of the eigenvalues of ``G / tr G``, which sum
    # to one, so the gradient is scaled to unit trace first and nothing acts on its size (it
    # is small in lattice units, and zero where the flow is at rest).
    g = entries(gradient)
    scale = norm_squared(g)
    inverse = 1 / torch.where(scale > 0, scale, torch.ones_like(scale)).sqrt()
    unit = tuple(tuple(x * inverse for x in row) for row in g)
    metric = gram(unit)
    determinant = (
        unit[0][0] * (unit[1][1] * unit[2][2] - unit[1][2] * unit[2][1])
        - unit[0][1] * (unit[1][0] * unit[2][2] - unit[1][2] * unit[2][0])
        + unit[0][2] * (unit[1][0] * unit[2][1] - unit[1][1] * unit[2][0])
    )
    # The cubic ``l^3 - l^2 + I2 l - I3 = 0`` of the eigenvalues, in its trigonometric form:
    # ``I2`` the second invariant and ``I3 = det G = (det g)^2``.
    second = 0.5 * (1.0 - norm_squared(metric))
    spread = numeric.clamp_eps(1 / 9 - second / 3)
    shift = 1 / 27 - second / 6 + determinant**2 / 2
    angle = torch.acos((shift / spread**1.5).clamp(-1.0, 1.0)) / 3
    radius = 2 * spread.sqrt()
    sigma_1, sigma_2, sigma_3 = (
        (1 / 3 + radius * torch.cos(angle)).sqrt(),
        (1 / 3 - radius * torch.cos(math.pi / 3 + angle)).clamp_min(0.0).sqrt(),
        (1 / 3 - radius * torch.cos(math.pi / 3 - angle)).clamp_min(0.0).sqrt(),
    )
    # ``sigma_1^2 >= 1/3``: no divisor to guard.
    return (
        scale.sqrt()
        * (sigma_3 * (sigma_1 - sigma_2) * (sigma_2 - sigma_3) / sigma_1**2)
    ).unsqueeze(1)


def require_dimension(operator_name: str, dimension: int) -> None:
    """
    Refuse a flow of *dimension* dimensions for which the closure is zero.

    Args:
        operator_name: The name of the closure, a key of ``GRADIENT_OPERATORS``.
        dimension: The number of spatial dimensions of the flow.

    Raises:
        ValueError: If no operator is registered under *operator_name*, or the closure is
            zero for any flow of *dimension* dimensions.
    """
    dimensions = gradient_operator(operator_name).dimensions
    if dimensions is not None and dimension not in dimensions:
        raise ValueError(
            f"eddy: {operator_name} is zero for any flow in {dimension} "
            f"dimensions, so it needs one in {sorted(dimensions)}."
        )


def eddy_viscosity(
    operator_name: str,
    constant_squared: float,
    velocity: Tensor,
    spacings: Sequence[float],
    numeric: Numeric,
) -> Tensor:
    """
    Return ``nu_t = (C dx)^2 D(g)`` of the closure *operator_name*.

    The viscosity has dimension ``L^2 / T``, in the solver's units.

    Args:
        operator_name: The name of the closure, a key of ``GRADIENT_OPERATORS``.
        constant_squared: The square ``C^2`` of the constant of the closure.
        velocity: The velocity, shape ``(B, D, *spatial)``.
        spacings: The cell width along each axis.
        numeric: The run's numeric. It supplies the guards of the closure.

    Returns:
        The eddy viscosity, shape ``(B, 1, *spatial)``.
    """
    frequency = gradient_operator(operator_name).frequency
    gradient = velocity_gradient(velocity, spacings)
    return (
        constant_squared * frequency(gradient, numeric) * (filter_width(spacings) ** 2)
    )


def test_filter(field: Tensor, dimension: int) -> Tensor:
    """
    Filter a field by ``(1/4, 1/2, 1/4)`` on each axis.

    The filter is the second-order central discretization of a box filter of twice the grid
    spacing.

    Args:
        field: The field, with the spatial axes last.
        dimension: The number of spatial axes.

    Returns:
        The filtered field, same shape as *field*.
    """
    for axis in range(-dimension, 0):
        field = (
            0.25 * torch.roll(field, 1, axis)
            + 0.5 * field
            + 0.25 * torch.roll(field, -1, axis)
        )
    return field


def dynamic_constant(
    velocity: Tensor, spacings: Sequence[float]
) -> tuple[Tensor, Tensor]:
    """
    Return the dynamic constant of the local dynamic gradient Smagorinsky model.

    The model is that of [@Rozema2022]. The gradient Smagorinsky model replaces
    the strain rate of Smagorinsky's model by the velocity gradient,
    ``tau_ij - tau_kk delta_ij / 3 = -2 C Delta^2 |grad u| d_j u_i``, with
    ``|grad u| = sqrt(2 d_i u_j d_i u_j)``. The Germano identity between the grid filter and a
    test filter then gives the constant in the least squares sense::

        C = max(L_ij M'_ij / (M'_kl M'_kl), 0),    L_ij = (u_i u_j)~ - u~_i u~_j,
        M'_ij = -2 (alpha Delta)^2 |grad u~| d_j u~_i + 2 Delta^2 (|grad u| d_j u_i)~.

    ``M'`` carries ``Delta^2`` in both terms. So the function finds ``C Delta^2`` when it uses the
    gradients of the spacings and omits ``Delta^2``. That is the length squared that the eddy
    viscosity ``2 C Delta^2 |grad u|`` takes.

    The constant is bounded to leading order. It needs no average and so no homogeneous
    direction. The function clips its negative values at zero. The smallest normal number guards
    the quotient against a zero denominator.

    Args:
        velocity: The velocity, shape ``(B, D, *spatial)``.
        spacings: The cell width along each axis.

    Returns:
        The constant ``C dx^2`` and the norm ``|grad u|`` of the velocity gradient, each of shape
        ``(B, 1, *spatial)``.
    """
    dimension = velocity.shape[1]
    gradient = velocity_gradient(velocity, spacings)
    norm = math.sqrt(2) * frobenius_norm(gradient)
    filtered = test_filter(velocity, dimension)
    filtered_gradient = velocity_gradient(filtered, spacings)
    filtered_norm = math.sqrt(2) * frobenius_norm(filtered_gradient)
    leonard = (
        test_filter(velocity[:, :, None] * velocity[:, None, :], dimension)
        - filtered[:, :, None] * filtered[:, None, :]
    )
    test_level = filtered_norm.unsqueeze(1) * filtered_gradient
    grid_level = test_filter(norm.unsqueeze(1) * gradient, dimension)
    model = -2 * TEST_FILTER_RATIO**2 * test_level + 2 * grid_level
    leonard, model = deviatoric(leonard), deviatoric(model)
    numerator = (leonard * model).flatten(1, 2).sum(dim=1, keepdim=True)
    denominator = model.flatten(1, 2).pow(2).sum(dim=1, keepdim=True)
    constant = numerator / denominator.clamp_min(dtype_tiny(denominator.dtype))
    return constant.clamp_min(0.0), norm


def dynamic_eddy_viscosity(
    velocity: Tensor, spacings: Sequence[float]
) -> tuple[Tensor, Tensor]:
    """
    Return the eddy viscosity ``2 C dx^2 |grad u|`` of the dynamic closure.

    It is the scalar of the symmetric form of the model ([@Rozema2022, Eq. 30]).

    Args:
        velocity: The velocity, shape ``(B, D, *spatial)``.
        spacings: The cell width along each axis.

    Returns:
        The eddy viscosity ``nu_t`` and the constant ``C dx^2`` it was found with, each of shape
        ``(B, 1, *spatial)``.
    """
    constant, norm = dynamic_constant(velocity, spacings)
    return 2 * constant * norm, constant


def eddy_viscosity_of(
    config: EddyConfig,
    velocity: Tensor,
    spacings: Sequence[float],
    numeric: Numeric,
) -> Tensor:
    """
    Return the eddy viscosity ``nu_t`` of the closure that *config* states.

    The closure is the dynamic closure or the one that has a constant
    (``GRADIENT_OPERATORS``).

    Args:
        config: The closure and its constant.
        velocity: The velocity, shape ``(B, D, *spatial)``.
        spacings: The cell width along each axis.
        numeric: The run's numeric. It supplies the guards of the closure.

    Returns:
        The eddy viscosity, shape ``(B, 1, *spatial)``.
    """
    if config.type in DYNAMIC_CLOSURES:
        return dynamic_eddy_viscosity(velocity, spacings)[0]
    return eddy_viscosity(
        config.type, config.static_constant**2, velocity, spacings, numeric
    )
