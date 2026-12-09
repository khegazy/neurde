# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The moments of a population, and the declaration of which sums a model's fields are.

A moment is a sum over the velocity nodes that the macroscopic variables are made of. A
population ``f_q`` carries the conserved fields of the model in its sums over the nodes
``c_q`` of its velocity set. The zeroth moment ``sum_q f_q`` is the mass of a mass
population. That is a density, or a height in shallow water. It is the energy of an
energy population. The first moment ``sum_q f_q c_q`` is the momentum. The second moment
``sum_q f_q |c_q|^2`` is the energy.

The physics decides which observable a moment is, and what is made of it: the velocity
``u = j / rho``, a temperature, a pressure. That the moments are these sums is kinetic
theory, the same for every physics and every solver. The nodes are an argument. They are
a lattice's, the same in every cell, or a quadrature's in a frame of each cell's own.

A model declares its moments as :class:`Moment` values. Each is a name and the weighted
:class:`Term` sums that it is made of. One population is enough for most: ``density`` is
the zeroth moment of ``F``. The total energy of the DUGKS gas is not. It is a second
moment of ``f`` plus a zeroth moment of ``g`` [@Kallikounis2022, Eq. 8]. The energy
population of the LBM carries twice the energy density. Each
model therefore states its own sums, and a reader sees which convention it uses.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from neurde.utils.compile import compile_enabled, fused

Tensor = torch.Tensor


def zeroth_moment(population: Tensor, node_axis: int = 1) -> Tensor:
    """
    Sum a population over its nodes: ``sum_q f_q``.

    Args:
        population: The population, of shape ``(B, Q, *grid)``. For a vector population
            it is ``(B, components, Q, *grid)``.
        node_axis: The axis that holds the nodes: ``1``, or ``2`` for a vector
            population.

    Returns:
        The sum, of shape ``(B, 1, *grid)``. A vector population gives one value for
        each component, of shape ``(B, components, *grid)``.
    """
    return torch.sum(population, dim=node_axis, keepdim=node_axis == 1)


def spread_zeroth(
    population: Tensor, weights: Tensor, rate: Tensor, node_axis: int = 1
) -> Tensor:
    """
    Add a rate to the zeroth moment of a population through the node weights.

    The sum over the nodes grows by ``rate``. On the nodes of a symmetric set the first
    moment does not change. The operation is the adjoint of :func:`zeroth_moment`.

    Args:
        population: The population, of shape ``(B, Q, *grid)``. For a vector population
            it is ``(B, components, Q, *grid)``.
        weights: The weights of the nodes, of shape ``(Q,)``.
        rate: The rate to add. For a scalar population it has shape ``(B, 1, *grid)``.
            For a vector population it has shape ``(B, components, *grid)``.
        node_axis: The axis that holds the nodes: ``1``, or ``2`` for a vector
            population.

    Returns:
        The population with the rate added, of the shape of ``population``.
    """
    ones = [1] * (population.ndim - node_axis - 1)
    shape = (1,) * node_axis + (-1, *ones)
    spread = weights.to(population).view(shape) * (
        rate if node_axis == 1 else rate.unsqueeze(2)
    )
    return population + spread


def first_moment(population: Tensor, velocities: Tensor) -> Tensor:
    """
    Sum a population against its node velocities: ``sum_q f_q c_q``.

    Args:
        population: The population, of shape ``(B, Q, *grid)``.
        velocities: The nodes ``c_q``. The shape is ``(Q, D)`` when every cell has the
            same nodes, as on a lattice. The shape is ``(B, Q, D, *grid)`` when each
            cell has a set of its own, as the peculiar velocities of a frame.

    Returns:
        The first moment, of shape ``(B, D, *grid)``.
    """
    if velocities.ndim == 2:
        if compile_enabled():
            return fused(first_moment_of_nodes)(population, velocities)
        return torch.tensordot(population, velocities, dims=([1], [0])).movedim(-1, 1)
    return (population.unsqueeze(2) * velocities).sum(dim=1)


def first_moment_of_nodes(population: Tensor, velocities: Tensor) -> Tensor:
    """
    Compute :func:`first_moment` for nodes that are the same in every cell, in one pass.

    The product with ``(Q, D)`` is a GEMM with two or three columns. cuBLAS runs it ten
    to fifty times off the memory floor. On ``D2Q9`` at 801 x 801 it takes 490 us,
    against 31 us as a sum that Inductor fuses.

    Args:
        population: The population, of shape ``(B, Q, *grid)``.
        velocities: The nodes, of shape ``(Q, D)``.

    Returns:
        The first moment, of shape ``(B, D, *grid)``.
    """
    num_nodes, num_dims = velocities.shape
    return torch.stack(
        [
            functools.reduce(
                torch.add,
                [population[:, q] * velocities[q, d] for q in range(num_nodes)],
            )
            for d in range(num_dims)
        ],
        dim=1,
    )


def third_moment(population: Tensor, velocities: Tensor) -> Tensor:
    """
    Sum a population against three node velocities: ``sum_q f_q c_qa c_qb c_qc``.

    With the peculiar velocities of a frame this is the centred third moment
    ``Q`` of the DUGKS heat flux.

    Args:
        population: The population, of shape ``(B, Q, *grid)``.
        velocities: The nodes, as in :func:`first_moment`.

    Returns:
        The third moment, of shape ``(B, D, D, D, *grid)``.
    """
    if velocities.ndim == 2:
        return torch.einsum(
            "bq...,qi,qj,qk->bijk...", population, velocities, velocities, velocities
        )
    return torch.einsum(
        "bq...,bqi...,bqj...,bqk...->bijk...",
        population,
        velocities,
        velocities,
        velocities,
    )


def second_moment_trace(population: Tensor, velocities: Tensor) -> Tensor:
    """
    Sum a population against the squared node speed: ``sum_q f_q |c_q|^2``.

    Args:
        population: The population, of shape ``(B, Q, *grid)``.
        velocities: The nodes, as in :func:`first_moment`.

    Returns:
        The trace of the second moment, of shape ``(B, 1, *grid)``.
    """
    if velocities.ndim == 2:
        speed_squared = (velocities * velocities).sum(dim=-1)
        return torch.tensordot(population, speed_squared, dims=([1], [0])).unsqueeze(1)
    return (population * (velocities * velocities).sum(dim=2)).sum(dim=1, keepdim=True)


@dataclass(frozen=True, slots=True)
class Term:
    """
    A factor times the moment of one population.

    The moment has order ``order`` (0, 1 or 2). ``population`` is the name of the
    population in the dict that the moment is evaluated on. Only a zeroth moment is
    taken of a vector population, which has its nodes on axis 2.

    Args:
        population: The name of the population in the dict that the moment is evaluated
            on.
        order: The order of the moment: 0, 1 or 2.
        factor: The factor that multiplies the moment.
        node_axis: The axis where the population holds its nodes.

    Raises:
        ValueError: If ``order`` is not 0, 1 or 2, or if ``node_axis`` is not 1 for a
            moment of order above 0.
    """

    population: str
    order: int
    factor: float = 1.0
    node_axis: int = 1

    def __post_init__(self) -> None:
        if self.order not in (0, 1, 2):
            raise ValueError(f"a moment is of order 0, 1 or 2, not {self.order}")
        if self.node_axis != 1 and self.order != 0:
            raise ValueError("only a zeroth moment is taken over another node axis")

    def evaluate(
        self, populations: Mapping[str, Tensor], nodes: Tensor | Mapping[str, Tensor]
    ) -> Tensor:
        """
        Evaluate the term on a set of populations.

        Args:
            populations: The populations by name.
            nodes: The velocity nodes of every population as one tensor, or of each
                population by name.

        Returns:
            The factor times the moment.
        """
        population = populations[self.population]
        if self.order == 0:
            value = zeroth_moment(population, self.node_axis)
        else:
            velocities = nodes[self.population] if isinstance(nodes, Mapping) else nodes
            kernel = first_moment if self.order == 1 else second_moment_trace
            value = kernel(population, velocities)
        return value if self.factor == 1.0 else self.factor * value


@dataclass(frozen=True, slots=True, init=False)
class Moment:
    """
    A conserved field of the model, as the sum of its :class:`Term` values.

    When a zeroth-order term makes the sum of a population the field, ``name`` is the
    quantity of the units table that the population carries the dimension of (see
    :func:`summed_moments`). Such fields are ``density`` of ``F`` and
    ``energy_density`` of the ``G`` of the LBM.

    Args:
        name: The name of the field.
        *terms: The terms to sum. At least one.

    Raises:
        ValueError: If there is no term.

    Attributes:
        name: The name of the field.
        terms: The terms, in the order given.
    """

    name: str
    terms: tuple[Term, ...]

    def __init__(self, name: str, *terms: Term) -> None:
        if not terms:
            raise ValueError(f"the moment {name!r} has no terms")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "terms", terms)

    def evaluate(
        self, populations: Mapping[str, Tensor], nodes: Tensor | Mapping[str, Tensor]
    ) -> Tensor:
        """
        Evaluate the moment on a set of populations.

        Args:
            populations: The populations by name.
            nodes: The velocity nodes of every population as one tensor, or of each
                population by name.

        Returns:
            The sum of the terms.
        """
        first, *rest = (term.evaluate(populations, nodes) for term in self.terms)
        return sum(rest, start=first)


def summed_moments(moments: Sequence[Moment]) -> dict[str, str]:
    """
    Pair each population with the moment that its unweighted sum is.

    The dimension of that moment is the dimension of the population:
    ``sum_q X_q ~ <moment>`` forces ``[X_q]``. A population is paired by its
    zeroth-order terms alone. A second moment ``sum f |c|^2`` has a different dimension.
    A population that is the zeroth moment of two moments has no one dimension.

    Args:
        moments: The moments that the model declares.

    Returns:
        The name of the moment for each population name.

    Raises:
        ValueError: If a population is the zeroth moment of two moments.
    """
    moment_of: dict[str, str] = {}
    for declared in moments:
        for term in declared.terms:
            if term.order != 0:
                continue
            paired = moment_of.setdefault(term.population, declared.name)
            if paired != declared.name:
                raise ValueError(
                    f"population {term.population!r} is the zeroth moment of both "
                    f"{paired!r} and {declared.name!r}"
                )
    return moment_of
