# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define VectorEquilibriumRenormalization and VectorIdentity for the vector output layout.

The layout ``(B, 2, Q, ...)`` is the output of the MHD ``Gmag`` methods. The
renormalization maps it to the equilibrium ``Gmageq``. ``VECTOR_RENORMALIZATION_REGISTRY``
maps a name to a class, and ``register_vector_equilibrium_renormalization`` adds one.

The file is separate from ``renormalization.py``. Its base class has a component axis,
and its constructor takes no ``Numeric`` and no mass observable. Only
``learned.equilibrium`` imports it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from torch import Tensor, nn

if TYPE_CHECKING:
    from neurde.lattice import Lattice


class VectorEquilibriumRenormalization(nn.Module, ABC):
    """
    The map from the vector output ``(B, 2, Q, ...)`` to ``Gmageq``.

    The vector output is the layout of the MHD ``Gmag`` methods.

    Args:
        lattice: The velocity set of the population.
        physics_parameters: The physics parameters, by name.
        label: Label of the population.
    """

    def __init__(
        self,
        *,
        lattice: Lattice,
        physics_parameters: Mapping[str, Any],
        label: str,
    ) -> None:
        super().__init__()
        self.lattice = lattice
        self.physics_parameters = physics_parameters
        self.label = label

    @abstractmethod
    def forward(
        self,
        raw_output: Tensor,
        variables: Mapping[str, Tensor],
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """
        Return the equilibrium and the extra outputs.

        Args:
            raw_output: The method output, shape ``(B, 2, Q, *spatial)``.
            variables: The observables, by name.

        Returns:
            The equilibrium ``Gmageq``, shape ``(B, 2, Q, *spatial)``, and the extra
            outputs, by name. ``LearnedEquilibrium`` writes each extra output to
            ``fields.dists``.
        """


# The registered vector renormalization classes, by name.
VECTOR_RENORMALIZATION_REGISTRY: dict[str, type[VectorEquilibriumRenormalization]] = {}


def register_vector_equilibrium_renormalization[
    TRenorm: type[VectorEquilibriumRenormalization]
](name: str) -> Callable[[TRenorm], TRenorm]:
    """
    Return the decorator that registers a vector renormalization class under a name.

    The decorator returns the class unchanged. It raises ``TypeError`` for a class that
    is not a ``VectorEquilibriumRenormalization`` subclass. It raises ``ValueError``
    when another class already holds the name.

    Args:
        name: The renormalization name, the ``renormalization`` of a closure config
            with the ``vector_2`` output layout.

    Returns:
        The decorator.
    """

    def decorator(cls: TRenorm) -> TRenorm:
        if not issubclass(cls, VectorEquilibriumRenormalization):
            raise TypeError(
                f"Cannot register '{cls.__name__}': must be a subclass of "
                f"VectorEquilibriumRenormalization, got {cls.__mro__}."
            )
        existing = VECTOR_RENORMALIZATION_REGISTRY.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Duplicate vector equilibrium renormalization registration for "
                f"'{name}': {existing.__module__}.{existing.__name__} vs "
                f"{cls.__module__}.{cls.__name__}"
            )
        VECTOR_RENORMALIZATION_REGISTRY[name] = cls
        return cls

    return decorator


@register_vector_equilibrium_renormalization("identity")
class VectorIdentity(VectorEquilibriumRenormalization):
    """
    The vector renormalization that returns the output unchanged.

    It serves the linear MHD ``Gmag`` methods.
    """

    def forward(
        self, raw_output: Tensor, variables: Mapping[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """
        Return the raw output and no extra output.

        Args:
            raw_output: The method output, shape ``(B, 2, Q, *spatial)``.
            variables: The observables, by name. The renormalization ignores them.

        Returns:
            The raw output and an empty dict.
        """
        return raw_output, {}


def get_vector_equilibrium_renormalization(
    name: str,
) -> type[VectorEquilibriumRenormalization]:
    """
    Return the registered vector renormalization class of a name.

    Args:
        name: The renormalization name, such as ``identity``.

    Returns:
        The ``VectorEquilibriumRenormalization`` subclass.

    Raises:
        ValueError: If no vector renormalization has that name. The message lists the
            registered names.
    """
    try:
        return VECTOR_RENORMALIZATION_REGISTRY[name]
    except KeyError as exc:
        available = ", ".join(sorted(VECTOR_RENORMALIZATION_REGISTRY))
        raise ValueError(
            f"Unknown vector equilibrium renormalization {name!r}. "
            f"Available renormalizations: {available}."
        ) from exc
