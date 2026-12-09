# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Quadrature weights whose moments are as exact as the floats allow.

`lattice.py` calls `polish_weights` when it builds a `Lattice`. The search works on
plain floats and exact fractions and is longer than the `Lattice` class, so it has its
own file.

A velocity set is a quadrature of the Maxwellian at its reference temperature ``theta``.
Up to the order of the set, ``sum_q w_q = 1``, ``sum_q w_q c_a^2 = theta``,
``sum_q w_q c_a^4 = 3 theta^2`` and ``sum_q w_q c_a^2 c_b^2 = theta^2`` for ``a != b``.

The set stores the weights and the abscissae as floats. Each is rounded on its own, so
each moment is off by an ulp or so. ``weights.sum()`` rounds the error away, and any one
step hides it. A collision and an equilibrium built on the weights turn it into a
systematic gain or loss at every step. The zeroth moment is the mass of a periodic box.
The second moment is its energy. The equilibrium of the observables of a cell holds
``1 + (D/2)(m2/theta - 1)/C_v`` of the temperature of the cell.

:func:`polish_weights` moves the weights, a few ulps at most, to the float grid point
whose exact moments are nearest.
"""

from __future__ import annotations

import functools
import itertools
import math
from fractions import Fraction

import torch

EXHAUSTIVE_MOVES = 200_000
"""`polish_weights` tries every combination of moves up to this many."""

WEIGHT_ULP_SPAN = 8
"""The ulps, either way, that `polish_weights` can move an orbit of equal weights."""


def polish_weights(
    weights: torch.Tensor, nodes: torch.Tensor, reference_temperature: float
) -> torch.Tensor:
    """
    Return weights whose moments are as near the Maxwellian's as the floats allow.

    The nodes are the abscissae of the set, without any shift. Nodes that are images of
    each other under the reflections and axis permutations of the cube form an orbit.
    They have the same ``|c_a|``, in any order. All nodes of an orbit get one weight. It
    moves by up to `WEIGHT_ULP_SPAN` ulps from the weight of the first node. That makes
    the weights exactly symmetric, which a product of rounded factors is not, because
    ``(a b) c != (a c) b``. It also keeps the odd moments zero. Moving one node alone
    would break that. The function picks the move that is best by these criteria, in
    this order of priority:

    1. The exact sum of the weights nearest 1, the mass of a periodic box.
    2. The second moments ``sum w c_a^2`` nearest ``theta``, for the worst axis. This is
       the energy.
    3. The fourth moments ``sum w c_a^4`` and ``sum w c_a^2 c_b^2`` nearest
       ``3 theta^2`` and ``theta^2``, for the worst of them.
    4. The smallest move, in relative terms.

    The sum reaches 1 exactly on every velocity set of this package, in fp64 and fp32.
    The second moment reaches ``theta`` exactly on the sets whose abscissae are
    integers. On the Gauss-Hermite sets it stops where the rounded abscissae leave it.
    The moments of the weights are exact rationals throughout, because a float sum would
    round the error that the function looks for.

    Args:
        weights: The weights of the set, shape ``(Q,)``.
        nodes: The abscissae of the set, shape ``(Q, D)``.
        reference_temperature: The reference temperature ``theta`` of the set.

    Returns:
        The polished weights, with the shape, dtype and device of *weights*.
    """
    polished = _polished(
        tuple(weights.tolist()),
        tuple(map(tuple, nodes.tolist())),
        reference_temperature,
        weights.dtype,
    )
    return weights.new_tensor(polished)


EXACT_SCALE = 1 << 640
"""
Every moment is an integer multiple of ``1 / EXACT_SCALE``.

A float is a dyadic rational. The deepest term, ``w c^4`` of fp64 numbers, has a
denominator of about ``2**300``. Integers add faster than `Fraction`, which matters over
the thousands of moves that the search tries.
"""


def exact_integer(value: Fraction) -> int:
    """
    Return ``value * EXACT_SCALE`` as an integer.

    Args:
        value: A multiple of ``1 / EXACT_SCALE``, as every number of this module is.

    Returns:
        The integer multiple.

    Raises:
        ValueError: If *value* is not a multiple of ``1 / EXACT_SCALE``.
    """
    scaled = value * EXACT_SCALE
    if scaled.denominator != 1:
        raise ValueError(f"{value} is not a multiple of 1 / {EXACT_SCALE}")
    return scaled.numerator


def ulp_steps(value: float, dtype: torch.dtype) -> list[float]:
    """
    Return a value and its neighbours up to `WEIGHT_ULP_SPAN` floats either way.

    The value comes first. The neighbours follow, down and up alternately.

    Args:
        value: The weight to start from.
        dtype: The precision of the floats.

    Returns:
        The ``2 * WEIGHT_ULP_SPAN + 1`` candidate values.
    """
    toward = (torch.tensor(-math.inf, dtype=dtype), torch.tensor(math.inf, dtype=dtype))
    here = [torch.tensor(value, dtype=dtype)] * 3
    steps = [value]
    for _ in range(WEIGHT_ULP_SPAN):
        here[1] = torch.nextafter(here[1], toward[0])
        here[2] = torch.nextafter(here[2], toward[1])
        steps += [here[1].item(), here[2].item()]
    return steps


@functools.cache
def _polished(
    weights: tuple[float, ...],
    nodes: tuple[tuple[float, ...], ...],
    theta: float,
    dtype: torch.dtype,
) -> tuple[float, ...]:
    """Polish plain-number weights, cached because a lattice is built once."""
    dim = len(nodes[0])
    exact_nodes = [[Fraction(c) for c in row] for row in nodes]
    axes = range(dim)
    pairs = list(itertools.combinations(axes, 2))
    theta_exact = Fraction(theta)
    # What each moment is to be, in the order `moment_sums` returns them: the sum of
    # the weights, ``theta`` per axis, ``3 theta^2`` per axis and ``theta^2`` per pair.
    targets = [
        exact_integer(target)
        for target in (
            [Fraction(1)]
            + [theta_exact] * dim
            + [3 * theta_exact**2] * dim
            + [theta_exact**2] * len(pairs)
        )
    ]

    # The moments of unit weights on `members`: what one weight is multiplied by.
    def moment_sums(members: list[int]) -> list[Fraction]:
        rows = [exact_nodes[q] for q in members]
        return (
            [Fraction(len(rows))]
            + [sum((r[a] ** 2 for r in rows), Fraction(0)) for a in axes]
            + [sum((r[a] ** 4 for r in rows), Fraction(0)) for a in axes]
            + [
                sum((r[a] ** 2 * r[b] ** 2 for r in rows), Fraction(0))
                for a, b in pairs
            ]
        )

    orbits: dict[tuple[float, ...], list[int]] = {}
    for node, row in enumerate(nodes):
        orbits.setdefault(tuple(sorted(abs(c) for c in row)), []).append(node)

    # Per orbit, every move: the weight, its moments, and how far it moved relative to
    # the weights it replaces (summed over the orbit).
    moves: list[list[tuple[float, list[int], float]]] = []
    for members in orbits.values():
        sums = moment_sums(members)
        moves.append(
            [
                (
                    weight,
                    [exact_integer(Fraction(weight) * s) for s in sums],
                    sum(abs(weight - weights[q]) / weights[q] for q in members),
                )
                for weight in ulp_steps(weights[members[0]], dtype)
            ]
        )

    def errors(picks: tuple[int, ...]) -> list[int]:
        return [
            abs(sum(moves[o][k][1][i] for o, k in enumerate(picks)) - targets[i])
            for i in range(len(targets))
        ]

    def order(picks: tuple[int, ...]) -> tuple[int, int, int, float]:
        errs = errors(picks)
        return (
            errs[0],
            max(errs[1 : dim + 1]),
            max(errs[dim + 1 :], default=0),
            sum(moves[o][k][2] for o, k in enumerate(picks)),
        )

    if math.prod(len(orbit) for orbit in moves) <= EXHAUSTIVE_MOVES:
        # The sum first: only the combinations that come nearest 1 need their other
        # moments.
        combinations = list(itertools.product(*(range(len(orbit)) for orbit in moves)))
        sum_errors = [
            abs(sum(moves[o][k][1][0] for o, k in enumerate(picks)) - targets[0])
            for picks in combinations
        ]
        nearest = min(sum_errors)
        best = min(
            (
                picks
                for picks, error in zip(combinations, sum_errors, strict=True)
                if error == nearest
            ),
            key=order,
        )
    else:
        # Too many orbits to try every combination (an integer product of 7 nodes has
        # ten in 2-D): move one orbit, then two together (a residual in the sum that no
        # single orbit's step can absorb), to the best weights in the same order of
        # priority, until nothing improves.
        best = tuple(0 for _ in moves)
        improved = True
        while improved:
            improved = False
            for chosen in (1, 2):
                for orbits_moved in itertools.combinations(range(len(moves)), chosen):
                    trials = []
                    for ks in itertools.product(
                        *(range(len(moves[o])) for o in orbits_moved)
                    ):
                        trial = list(best)
                        for o, k in zip(orbits_moved, ks):
                            trial[o] = k
                        trials.append(tuple(trial))
                    candidate = min(trials, key=order)
                    if order(candidate) < order(best):
                        best, improved = candidate, True
    fixed = list(weights)
    for members, orbit, pick in zip(orbits.values(), moves, best, strict=True):
        for q in members:
            fixed[q] = orbit[pick][0]
    return tuple(fixed)
