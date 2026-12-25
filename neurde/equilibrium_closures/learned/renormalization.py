# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the equilibrium renormalizations that map a method output to populations.

A renormalization is a **form** and a **correction**. The form is a registered subclass
of ``EquilibriumRenormalization``: ``identity``, ``exponential`` or ``softmax``. The
correction gives the populations the moments of the orders that the config lists. No
renormalization names a population or a physics: each one asks the moment method of its
population, which the physics scheme writes.

The file is separate from the methods. The method and the renormalization are two stages
that ``LearnedEquilibrium`` composes independently. Only ``learned.equilibrium`` imports
this file. The base, its registry and its members share state and stay together.
"""

from __future__ import annotations

import itertools
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric
    from neurde.lattice import Lattice

type MomentOfState = Callable[[Mapping[str, Tensor], int], Tensor]
"""The moment method of a population: the variables and the order give the moment."""


def moment_matrix(velocities: Tensor, orders: Sequence[int]) -> Tensor:
    """
    Return the matrix that takes populations to their moments of the given orders.

    Args:
        velocities: The lattice velocities, shape ``(Q, D)``.
        orders: The orders of the moments.

    Returns:
        One row for each distinct component of each order, in the order of
        ``itertools.combinations_with_replacement(range(D), order)``, shape
        ``(rows, Q)``.

    Raises:
        ValueError: If the velocity set cannot give the rows independently.
    """
    dim = velocities.shape[1]
    matrix = torch.stack(
        [
            velocities[:, list(axes)].prod(dim=1)  # an empty product is 1
            for order in orders
            for axes in itertools.combinations_with_replacement(range(dim), order)
        ]
    )
    if torch.linalg.matrix_rank(matrix) < matrix.shape[0]:
        raise ValueError(
            f"the velocity set cannot give the moments of the orders {list(orders)} "
            "independently"
        )
    return matrix


class EquilibriumRenormalization(nn.Module, ABC):
    """
    The map from a method's raw output to the equilibrium populations.

    ``LearnedEquilibrium`` applies it to the method output. A subclass implements
    ``form``. ``forward`` applies the form and then the correction.

    Args:
        lattice: The velocity set of the population.
        physics_parameters: The physics parameters, by name. A form reads
            ``temperature`` here when the variables carry none.
        numeric: The dtype and device of the run.
        label: Label of the population, for messages.
        moment: The moment method of the population, or ``None`` when the physics
            states none.
        correct: The orders of the moments that the correction gives the populations.

    Raises:
        ValueError: If the form or the correction needs a moment method and *moment* is
            ``None``. Also if the velocity set cannot give the corrected orders.
    """

    needs_moment: ClassVar[bool] = False
    """Whether ``form`` calls ``self.moment``."""
    vector_layout: ClassVar[bool] = False
    """Whether ``form`` also takes the ``vector_2`` output ``(B, 2, Q, *spatial)``."""

    def __init__(
        self,
        *,
        lattice: Lattice,
        physics_parameters: Mapping[str, Any],
        numeric: Numeric,
        label: str,
        moment: MomentOfState | None = None,
        correct: Sequence[int] = (),
    ) -> None:
        super().__init__()
        self.lattice = lattice
        self.numeric = numeric
        self.physics_parameters = physics_parameters
        self.label = label
        self.moment_method = moment
        self.correct_orders = tuple(correct)
        if moment is None and (self.needs_moment or self.correct_orders):
            raise ValueError(
                f"population {label!r} has no moment method, so its renormalization "
                "can neither use nor correct a moment"
            )
        if not self.correct_orders:
            return
        velocities = lattice.velocities.detach().to("cpu", torch.float64)
        matrix = moment_matrix(velocities, self.correct_orders)
        self._rows = tuple(
            moment_matrix(velocities, (order,)).shape[0]
            for order in self.correct_orders
        )
        self.register_buffer("_matrix", numeric.tensor(matrix), persistent=False)
        self.register_buffer(
            "_pinv", numeric.tensor(torch.linalg.pinv(matrix)), persistent=False
        )

    def moment(self, variables: Mapping[str, Tensor], order: int) -> Tensor:
        """
        Return a moment of the population at equilibrium.

        Args:
            variables: The observables, by name.
            order: The order of the moment.

        Returns:
            The moment, as the method of the physics gives it.

        Raises:
            ValueError: If the population has no moment method.
        """
        if self.moment_method is None:
            raise ValueError(f"population {self.label!r} has no moment method")
        return self.moment_method(variables, order)

    def temperature(self, variables: Mapping[str, Tensor], like: Tensor) -> Tensor:
        """
        Return the temperature of the variables, the parameters or the lattice.

        Args:
            variables: The observables, by name.
            like: The tensor whose device, dtype and rank the result takes.

        Returns:
            The temperature, broadcastable to ``(B, 1, *spatial)``.
        """
        temperature = variables.get("temperature")
        if temperature is None:
            temperature = self.physics_parameters.get("temperature", None)
        if temperature is None:
            temperature = self.lattice.reference_temperature
        temperature = torch.as_tensor(temperature, device=like.device, dtype=like.dtype)
        if temperature.ndim < 2:
            temperature = temperature.view(*([1, 1] + [1] * (like.ndim - 2)))
        return temperature

    @abstractmethod
    def form(self, raw_output: Tensor, variables: Mapping[str, Tensor]) -> Tensor:
        """
        Return the populations before the correction.

        Args:
            raw_output: The method output, shape ``(B, Q, *spatial)``.
            variables: The observables, by name.

        Returns:
            The populations, shaped like *raw_output*.
        """

    def forward(self, raw_output: Tensor, variables: Mapping[str, Tensor]) -> Tensor:
        """
        Return the equilibrium populations: the form, then the correction.

        The correction is the smallest one, in the Euclidean norm of the populations,
        that gives the moments of the corrected orders. It does not keep the populations
        positive.

        Args:
            raw_output: The method output, shape ``(B, Q, *spatial)``.
            variables: The observables, by name.

        Returns:
            The equilibrium populations, shaped like *raw_output*.
        """
        populations = self.form(raw_output, variables)
        if not self.correct_orders:
            return populations
        # A run can have more velocity components than its lattice has axes.
        target = torch.cat(
            [
                self.moment(variables, order)[:, :rows].to(populations)
                for order, rows in zip(self.correct_orders, self._rows, strict=True)
            ],
            dim=1,
        )
        matrix = self._matrix.to(populations)
        residual = target - torch.einsum("mq,bq...->bm...", matrix, populations)
        return populations + torch.einsum(
            "qm,bm...->bq...", self._pinv.to(populations), residual
        )


# The registered renormalization classes, by name.
RENORMALIZATION_REGISTRY: dict[str, type[EquilibriumRenormalization]] = {}


def register_equilibrium_renormalization[TRenorm: type[EquilibriumRenormalization]](
    name: str,
) -> Callable[[TRenorm], TRenorm]:
    """
    Return the decorator that registers a renormalization class under a name.

    The decorator returns the class unchanged. It raises ``TypeError`` for a class that
    is not an ``EquilibriumRenormalization`` subclass. It raises ``ValueError`` when
    another class already holds the name.

    Args:
        name: The name of the form, the ``renormalization.form`` of the closure config.

    Returns:
        The decorator.
    """

    def decorator(cls: TRenorm) -> TRenorm:
        if not issubclass(cls, EquilibriumRenormalization):
            raise TypeError(
                f"Cannot register '{cls.__name__}': must be a subclass of "
                f"EquilibriumRenormalization, got {cls.__mro__}."
            )
        existing = RENORMALIZATION_REGISTRY.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Duplicate equilibrium renormalization registration for '{name}': "
                f"{existing.__module__}.{existing.__name__} vs "
                f"{cls.__module__}.{cls.__name__}"
            )
        RENORMALIZATION_REGISTRY[name] = cls
        return cls

    return decorator


@register_equilibrium_renormalization("identity")
class Identity(EquilibriumRenormalization):
    """The form that returns the raw output unchanged."""

    vector_layout = True

    def form(self, raw_output: Tensor, variables: Mapping[str, Tensor]) -> Tensor:
        """
        Return the raw output.

        Args:
            raw_output: The method output, shape ``(B, Q, *spatial)``.
            variables: The observables, by name.

        Returns:
            The populations, shaped like *raw_output*.
        """
        return raw_output


@register_equilibrium_renormalization("exponential")
class Exponential(EquilibriumRenormalization):
    """The form ``exp(raw)``."""

    def form(self, raw_output: Tensor, variables: Mapping[str, Tensor]) -> Tensor:
        """
        Return the exponential of the raw output.

        Args:
            raw_output: The method output, shape ``(B, Q, *spatial)``.
            variables: The observables, by name.

        Returns:
            The populations, shaped like *raw_output*.
        """
        return torch.exp(raw_output)


@register_equilibrium_renormalization("softmax")
class Softmax(EquilibriumRenormalization):
    """
    The positive form that has the zeroth moment: ``m0`` times a softmax.

    The softmax runs over the lattice channels of ``raw + log w``, with ``w`` the
    lattice weights held above the floor of the precision: the weights of a shifted
    lattice are not positive at every temperature.
    """

    needs_moment = True

    def form(self, raw_output: Tensor, variables: Mapping[str, Tensor]) -> Tensor:
        """
        Return the zeroth moment times a softmax of the raw output and the log weights.

        Args:
            raw_output: The method output, shape ``(B, Q, *spatial)``.
            variables: The observables, by name.

        Returns:
            The populations, shaped like *raw_output*.
        """
        weights = self.lattice.weights(self.temperature(variables, raw_output)).to(
            raw_output
        )
        log_weights = torch.log(self.numeric.clamp_floor(weights))
        moment0 = self.moment(variables, 0).to(raw_output)
        return torch.softmax(raw_output + log_weights, dim=1) * moment0


def get_equilibrium_renormalization(name: str) -> type[EquilibriumRenormalization]:
    """
    Return the registered renormalization class of a name.

    Args:
        name: The name of the form.

    Returns:
        The ``EquilibriumRenormalization`` subclass.

    Raises:
        ValueError: If no renormalization has that name. The message lists the
            registered names.
    """
    try:
        return RENORMALIZATION_REGISTRY[name]
    except KeyError as exc:
        available = ", ".join(sorted(RENORMALIZATION_REGISTRY))
        raise ValueError(
            f"Unknown equilibrium renormalization {name!r}. "
            f"Available renormalizations: {available}."
        ) from exc
