# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The nodes, weights and links of a velocity set, computed from its name.

A `VelocitySet` is plain numbers, with no tensors and no precision. The lattice config
and the context builder read the dimension and the reference temperature from it without
building any tensor. `lattice.py` builds the tensors from it, and `isometry.py` imports
its exactness tolerance.

A name ``D{d}Q{q}`` gives the nodes, weights, links and exactness of the set. Where the
mathematics leaves it free, a reference temperature is needed too. A velocity set is a
quadrature of the Maxwellian ``exp(-c^2 / 2 T) / (2 pi T)^(D/2)`` at its reference
temperature ``T_L``. Its weights ``w_q`` make ``sum_q w_q c^alpha`` equal to the
Gaussian moment for every monomial up to the exactness of the set. The sets are products
of a 1-D rule of ``n`` nodes, with ``Q = n**D``:

* For even ``n`` the rule is Gauss-Hermite. Its nodes are irrational and ``T_L = 1``.
* For odd ``n`` the nodes are the integers ``0, +-1, ..., +-m``, with ``n = 2m + 1``.
  The moments ``0, 2, ..., 2m`` fix the weights:
  ``sum_k w_k c_k^(2j) = (2j - 1)!! T^j``. These weights are polynomials in ``T``. They
  are the Levermore weight of a lattice whose nodes stay put while the flow temperature
  moves. For ``n = 3``, ``w = (1 - T, T / 2)``. The next moment, ``2m + 2``, fixes
  ``T_L`` when it has a real root. That gives ``1/3`` for ``n = 3`` (the D1Q3 of D2Q9
  and D3Q27) and ``0.69795...`` for ``n = 7`` (D2Q49, D3Q343). For ``n = 5, 9, ...`` it
  has no real root. Then ``T_L`` is a design choice, and the caller states it.

References:
- [@Shan2006]: the Gauss-Hermite lattices.
- [@Chikatamarla2009; @Frapolli2015]: the integer lattices, ``T_L = 0.6979...``.
- [@Levermore1996]: the moment-closed weights.
"""

from __future__ import annotations

import functools
import itertools
import math
import re
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np

EXACTNESS_TOLERANCE = 1e-9
"""
The error up to which a float counts as the exact value it was computed to be.

It applies to a moment against the Gaussian one, and to a node against the integer or
the abscissa it stands for. The Hermite abscissae are irrational, so a match is by value
and not by equality.
"""

_NAME = re.compile(r"D(\d+)Q(\d+)")


@dataclass(frozen=True)
class DynamicWeights:
    """
    The weights of a set whose integer nodes stay put while the temperature moves.

    The weight of a node is the product over axes of the weight of its 1-D orbit
    ``|c_d|``. Each orbit weight is a polynomial in ``T``.

    Args:
        orbit_of: The 1-D orbit of each component of each node, shape ``(Q, D)``.
        polynomials: The coefficients of ``T^0, T^1, ...`` of each orbit weight, indexed
            by orbit.
    """

    orbit_of: tuple[tuple[int, ...], ...]
    polynomials: tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class VelocitySet:
    """
    A velocity set, in plain numbers, with no tensors and no precision.

    Args:
        name: The name ``D{d}Q{q}``, in upper case.
        D: The dimension.
        Q: The number of nodes.
        reference_temperature: The reference temperature ``T_L``.
        nodes: The abscissae at ``T_L``, unshifted, shape ``(Q, D)``.
        weights: The static weights at ``T_L``, shape ``(Q,)``.
        links: The integer links, or `None` when the abscissae are not integers.
        hermite_order: The order ``n`` of the Gauss-Hermite rule that the set is exact
            to along every axis. ``sum w c^k`` is the Gaussian moment for every
            ``k <= 2 n - 1``.
        dynamic: The temperature-dependent weights, or `None` for a set that has them
            only at ``T_L``.
    """

    name: str
    D: int
    Q: int
    reference_temperature: float
    nodes: tuple[tuple[float, ...], ...]
    weights: tuple[float, ...]
    links: tuple[tuple[int, ...], ...] | None
    hermite_order: int
    dynamic: DynamicWeights | None


# -- exact rational helpers ---------------------------------------------------------


def double_factorial_odd(n: int) -> int:
    """
    Return ``(n - 1)!!`` for even *n*, the Gaussian moment ``E[x^n]`` at unit variance.

    Args:
        n: An even number.

    Returns:
        The product of the odd numbers below *n*.
    """
    return math.prod(range(1, n, 2))


def solve_exactly(
    matrix: list[list[Fraction]], rhs: list[Fraction]
) -> list[Fraction] | None:
    """
    Solve ``matrix x = rhs`` by exact elimination.

    Rows can outnumber unknowns. The function returns `None` when the system is
    inconsistent. An under-determined system is an error.

    Args:
        matrix: The rows of the coefficient matrix, as exact fractions.
        rhs: The right-hand side, one fraction for each row.

    Returns:
        The solution, or `None` if the system is inconsistent.

    Raises:
        ValueError: If the system is under-determined.
    """
    rows = [row[:] + [b] for row, b in zip(matrix, rhs, strict=True)]
    unknowns = len(matrix[0])
    pivot_row = 0
    for column in range(unknowns):
        pivot = next(
            (r for r in range(pivot_row, len(rows)) if rows[r][column] != 0), None
        )
        if pivot is None:
            raise ValueError("the moment conditions do not determine the weights")
        rows[pivot_row], rows[pivot] = rows[pivot], rows[pivot_row]
        scale = rows[pivot_row][column]
        rows[pivot_row] = [x / scale for x in rows[pivot_row]]
        for r in range(len(rows)):
            if r != pivot_row and rows[r][column] != 0:
                factor = rows[r][column]
                rows[r] = [x - factor * y for x, y in zip(rows[r], rows[pivot_row])]
        pivot_row += 1
    if any(row[-1] != 0 for row in rows[unknowns:]):
        return None
    return [rows[i][-1] for i in range(unknowns)]


# -- 1-D rules ----------------------------------------------------------------------


@dataclass(frozen=True)
class AxisRule:
    """
    A 1-D quadrature: its nodes, its weights and how it moves.

    The nodes come in this order: rest first, then each ``|c|`` from the smallest, with
    ``+`` before ``-``. A product inherits the order.

    Args:
        nodes: The abscissae.
        weights: The weights, one for each node.
        integer: Whether the nodes are integers.
        polynomials: The weight of each orbit ``|c| = 0, 1, ..., m`` as a polynomial in
            ``T``. `None` for a rule without temperature-dependent weights.
        orbit_of: The orbit of each node. For integer nodes it is ``|c|``.
    """

    nodes: tuple[float, ...]
    weights: tuple[float, ...]
    integer: bool
    polynomials: tuple[tuple[float, ...], ...] | None
    orbit_of: tuple[int, ...]


def integer_weight_polynomials(m: int) -> list[list[Fraction]]:
    """
    Return the weight polynomials of the integer rule on ``0, +-1, ..., +-m``.

    Entry ``coefficients[k][j]`` is the coefficient of ``T^j`` in the weight of the
    orbit ``|c| = k``. The weights solve ``sum_k mult_k w_k k^(2j) = (2j - 1)!! T^j``
    for ``j = 0..m``, with ``mult_0 = 1`` and ``mult_k = 2`` otherwise. The matrix is
    fixed, so each power of ``T`` has its own exact solve.

    Args:
        m: The largest ``|c|``. The rule has ``2 m + 1`` nodes.

    Returns:
        The coefficients, as exact fractions, indexed by orbit and then by power of
        ``T``.
    """
    mult = [Fraction(1)] + [Fraction(2)] * m
    matrix = [
        [
            mult[k] * Fraction(k) ** (2 * j) if (k or j == 0) else Fraction(0)
            for k in range(m + 1)
        ]
        for j in range(m + 1)
    ]
    columns: list[list[Fraction]] = []
    for j in range(m + 1):
        rhs = [Fraction(0)] * (m + 1)
        rhs[j] = Fraction(double_factorial_odd(2 * j))
        solution = solve_exactly(matrix, rhs)
        assert solution is not None
        columns.append(solution)
    return [[columns[j][k] for j in range(m + 1)] for k in range(m + 1)]


def next_moment_polynomial(m: int) -> list[Fraction]:
    """
    Return the polynomial for the error of the first moment the rule misses.

    The integer rule of ``m`` orbits does not fit the moment ``2m + 2``. The error is
    ``sum w c^(2m+2) - (2m + 1)!! T^(m+1)``. Its real root is the temperature at which
    the rule is exact one moment further.

    Args:
        m: The largest ``|c|`` of the integer rule.

    Returns:
        The coefficients of the error polynomial, ``T^0`` first.
    """
    coefficients = integer_weight_polynomials(m)
    mult = [Fraction(1)] + [Fraction(2)] * m
    error = [
        sum(
            (
                mult[k] * Fraction(k) ** (2 * m + 2) * coefficients[k][j]
                for k in range(1, m + 1)
            ),
            Fraction(0),
        )
        for j in range(m + 1)
    ] + [Fraction(-double_factorial_odd(2 * m + 2))]
    return error


def exact_temperature(m: int) -> float | None:
    """
    Return the temperature at which an integer rule is exact one moment further.

    The rule has ``m`` orbits. The temperature is real and positive. It is ``1/3`` for
    ``m = 1`` and ``0.69795...`` for ``m = 3``.

    Args:
        m: The largest ``|c|`` of the integer rule.

    Returns:
        The temperature, or `None` if the error polynomial has no single positive real
        root.
    """
    descending = [float(c) for c in reversed(next_moment_polynomial(m))]
    real = [
        r.real
        for r in np.roots(descending)
        if abs(r.imag) < EXACTNESS_TOLERANCE and r.real > EXACTNESS_TOLERANCE
    ]
    return float(real[0]) if len(real) == 1 else None


def integer_rule(n: int, temperature: float) -> AxisRule:
    """
    Return the integer rule on ``0, +-1, ..., +-m`` at a temperature.

    Args:
        n: The number of nodes, ``2 m + 1``. It is odd.
        temperature: The temperature ``T`` of the weights.

    Returns:
        The rule.
    """
    m = (n - 1) // 2
    coefficients = integer_weight_polynomials(m)
    # The 3-node rule is exact at 1/3, a fraction a float cannot hold.
    T = Fraction(1, 3) if math.isclose(temperature, 1 / 3) else Fraction(temperature)
    orbit_weights = [
        sum((c * T**j for j, c in enumerate(row)), Fraction(0)) for row in coefficients
    ]
    nodes = [0] + [s * k for k in range(1, m + 1) for s in (1, -1)]
    return AxisRule(
        nodes=tuple(float(c) for c in nodes),
        weights=tuple(float(orbit_weights[abs(c)]) for c in nodes),
        integer=True,
        polynomials=tuple(tuple(float(c) for c in row) for row in coefficients),
        orbit_of=tuple(abs(c) for c in nodes),
    )


def hermite_roots_and_weights(n: int) -> list[tuple[float, float]]:
    """
    Return the non-negative roots of ``He_n`` and their Gauss weights.

    The weights sum to 1. The function runs Newton's method on the three-term recurrence
    in 60 digits, started from the float roots. Each result is correctly rounded. The
    weight is ``w = (n - 1)! / (n He_{n-1}(x)^2)``. A float root that is polished only
    in floats is a few ulps off. The moments of a quadrature, its mass and its energy,
    show that error at every step.

    Args:
        n: The number of nodes of the rule.

    Returns:
        The pairs ``(root, weight)``, sorted by root.
    """
    with localcontext() as context:
        context.prec = 60

        def recurrence(x: Decimal) -> tuple[Decimal, Decimal]:
            previous, current = Decimal(1), x
            for k in range(1, n):
                previous, current = current, x * current - k * previous
            return current, previous

        result = []
        for guess in np.polynomial.hermite_e.hermegauss(n)[0]:
            if guess < -EXACTNESS_TOLERANCE:
                continue
            x = Decimal(float(guess))
            for _ in range(8):
                he_n, he_prev = recurrence(x)
                x -= he_n / (n * he_prev)
            if abs(x) < Decimal(10) ** -40:
                x = Decimal(0)
            _, he_prev = recurrence(x)
            weight = Decimal(math.factorial(n - 1)) / (n * he_prev * he_prev)
            result.append((float(x), float(weight)))
        return sorted(result)


def gauss_hermite_rule(n: int) -> AxisRule:
    """
    Return the ``n``-point Gauss-Hermite rule for ``N(0, 1)``.

    The nodes have the order of an `AxisRule`.

    Args:
        n: The number of nodes.

    Returns:
        The rule.
    """
    nodes: list[float] = []
    weights: list[float] = []
    orbit_of: list[int] = []
    for orbit, (x, w) in enumerate(hermite_roots_and_weights(n)):
        for c in (x,) if x == 0 else (x, -x):
            nodes.append(c)
            weights.append(w)
            orbit_of.append(orbit)
    return AxisRule(
        nodes=tuple(nodes),
        weights=tuple(weights),
        integer=False,
        polynomials=None,
        orbit_of=tuple(orbit_of),
    )


def axis_rule(n: int, temperature: float | None) -> tuple[AxisRule, float]:
    """
    Return the 1-D rule of ``n`` nodes and its reference temperature.

    Args:
        n: The number of nodes. At least 2.
        temperature: The reference temperature that the caller states. `None` means the
            rule fixes it.

    Returns:
        A tuple of the rule and its reference temperature.

    Raises:
        ValueError: If ``n`` is below 2, if the stated temperature differs from the one
            that the rule fixes, or if the rule leaves the temperature free and the
            caller states none.
    """
    if n < 2:
        raise ValueError(f"a 1-D rule needs at least 2 nodes, got {n}")
    if n % 2 == 0:
        if temperature not in (None, 1.0):
            raise ValueError(
                f"the {n}-point Gauss-Hermite rule has reference temperature 1; "
                f"got {temperature}"
            )
        return gauss_hermite_rule(n), 1.0
    m = (n - 1) // 2
    fixed = exact_temperature(m)
    if fixed is None:
        if temperature is None:
            raise ValueError(
                f"the {n}-node integer rule has no temperature at which it is exact "
                "one moment further: state lattice.reference_temperature "
                "(1 is the common choice)"
            )
        return integer_rule(n, temperature), temperature
    if temperature is not None and not math.isclose(temperature, fixed):
        raise ValueError(
            f"the {n}-node integer rule is fixed at reference temperature {fixed!r}; "
            f"got {temperature}"
        )
    return integer_rule(n, fixed), fixed


def axis_exact_degree(rule: AxisRule, temperature: float) -> int:
    """
    Return the largest degree up to which a rule gives the Gaussian moments.

    The degree ``d`` is the largest one with ``sum w c^k`` equal to the Gaussian moment
    for every ``k <= d``.

    Args:
        rule: The 1-D rule.
        temperature: The reference temperature of the rule.

    Returns:
        The degree.
    """
    nodes = np.array(rule.nodes)
    weights = np.array(rule.weights)
    degree = 0
    for k in range(1, 4 * len(nodes) + 2):
        exact = double_factorial_odd(k) * temperature ** (k // 2) if k % 2 == 0 else 0.0
        got = float(np.sum(weights * nodes**k))
        if abs(got - exact) > EXACTNESS_TOLERANCE * max(abs(exact), 1.0):
            break
        degree = k
    return degree


# -- products ------------------------------------------------------------------------


def shell_order(
    nodes: list[tuple[float, ...]], positions: list[tuple[int, ...]]
) -> list[int]:
    """
    Return the indices that order the nodes by shell.

    The order is by ``|c|^2`` first and then by the axis positions, in the order of the
    1-D rule. The rest node comes first, and the shells follow outward.

    Args:
        nodes: The abscissae, one tuple of ``D`` values for each node.
        positions: The position of each node in the 1-D rule, along each axis.

    Returns:
        The node indices in shell order.
    """
    return sorted(
        range(len(nodes)),
        key=lambda q: (round(sum(c * c for c in nodes[q]), 9), positions[q]),
    )


def integer_links(
    nodes: tuple[tuple[float, ...], ...],
) -> tuple[tuple[int, ...], ...] | None:
    """
    Return the nodes as integer links, or `None` when a node is not an integer.

    A node counts as an integer when it is within `EXACTNESS_TOLERANCE` of one.

    Args:
        nodes: The abscissae, one tuple of ``D`` values for each node.

    Returns:
        The rounded nodes, or `None`.
    """
    rounded = tuple(tuple(round(c) for c in row) for row in nodes)
    ok = all(
        abs(c - r) < EXACTNESS_TOLERANCE
        for row, rr in zip(nodes, rounded)
        for c, r in zip(row, rr)
    )
    return rounded if ok else None


def product_set(name: str, D: int, n: int, temperature: float | None) -> VelocitySet:
    """
    Build the velocity set that is the ``D``-fold product of an ``n``-node rule.

    The nodes are in shell order.

    Args:
        name: The name of the set.
        D: The dimension.
        n: The number of nodes of the 1-D rule.
        temperature: The reference temperature that the caller states, or `None`.

    Returns:
        The velocity set, with ``Q = n**D`` nodes.
    """
    rule, T_L = axis_rule(n, temperature)
    positions_1d = list(range(n))
    members = list(itertools.product(positions_1d, repeat=D))
    nodes_all = [tuple(rule.nodes[p] for p in m) for m in members]
    order = shell_order(nodes_all, members)
    members = [members[q] for q in order]
    nodes = tuple(tuple(rule.nodes[p] for p in m) for m in members)
    weights = tuple(math.prod(rule.weights[p] for p in m) for m in members)
    degree = axis_exact_degree(rule, T_L)
    dynamic = None
    if rule.polynomials is not None:
        dynamic = DynamicWeights(
            orbit_of=tuple(tuple(rule.orbit_of[p] for p in m) for m in members),
            polynomials=rule.polynomials,
        )
    return VelocitySet(
        name=name,
        D=D,
        Q=n**D,
        reference_temperature=T_L,
        nodes=nodes,
        weights=weights,
        links=integer_links(nodes),
        hermite_order=(degree + 1) // 2,
        dynamic=dynamic,
    )


@functools.cache
def velocity_set(name: str, reference_temperature: float | None = None) -> VelocitySet:
    """
    Return the velocity set named ``D{d}Q{q}``.

    The number ``q`` must be ``n**d``, the product of the ``n``-node 1-D rule. The set
    takes *reference_temperature* only where the mathematics leaves it free. That is
    where no real root fixes it, as for ``n = 5, 9, ...``. The temperature is then
    required.

    Args:
        name: The name of the set, in any case.
        reference_temperature: The reference temperature ``T_L``. `None` means the rule
            fixes it.

    Returns:
        The velocity set. The function caches it.

    Raises:
        ValueError: If *name* is not a velocity set name or ``q`` is not ``n**d``.

    Examples:
        >>> from neurde.api.core import velocity_set
        >>> D2Q9 = velocity_set("d2q9")
        >>> D2Q9.name, D2Q9.D, D2Q9.Q
        ('D2Q9', 2, 9)
        >>> round(sum(D2Q9.weights), 12)
        1.0

        The rule fixes the reference temperature of ``D2Q9`` at ``c_s^2 = 1/3``:

        >>> round(D2Q9.reference_temperature, 6)
        0.333333

        A name needs ``q = n**d``:

        >>> velocity_set("D2Q10")
        Traceback (most recent call last):
            ...
        ValueError: D2Q10: 10 is not a power 2 of a node count
    """
    key = name.upper()
    match = _NAME.fullmatch(key)
    if match is None:
        raise ValueError(f"{name!r} is not a velocity set name (D<d>Q<q>)")
    D, Q = int(match[1]), int(match[2])
    n = round(Q ** (1.0 / D)) if D > 0 else 0
    if D < 1 or n**D != Q:
        raise ValueError(f"{key}: {Q} is not a power {D} of a node count")
    return product_set(key, D, n, reference_temperature)
