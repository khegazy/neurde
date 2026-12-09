# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The binding of the Grad population contracts to the lattices of a finite-volume run.

:class:`PopulationLatticeMap` lets the mass and the energy population use different
velocity sets. For example, ``f`` is on D2Q16 and ``g`` is on D2Q9 in [@Kallikounis2024]. The finite-volume
solver and the kinetics of the co-moving frames import it, so it sits apart from both. Geometry, ``FaceAxis`` and the Hermite-4 Grad-``f`` ownership
stay on :attr:`~PopulationLatticeMap.primary`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from neurde.kinetic.contracts import GradPopulationContract
from neurde.lattice.lattice import Lattice


@dataclass(frozen=True)
class PopulationLatticeMap:
    """
    The immutable stencil map of a kinetic model with several populations.

    Args:
        primary: The lattice that owns the geometry and the Grad-``f``.
        by_contract: The lattice of each Grad contract. :meth:`for_contract` returns
            ``primary`` for a contract that is missing here, as a model with one lattice
            needs.
    """

    primary: Lattice
    by_contract: Mapping[GradPopulationContract, Lattice]

    @classmethod
    def single(cls, lattice: Lattice) -> PopulationLatticeMap:
        """
        Bind every Grad contract to one lattice.

        Args:
            lattice: The lattice of ``f``, of ``g`` and of the geometry.

        Returns:
            The map in which all contracts share *lattice*.
        """
        return cls.from_contracts(
            lattice,
            {GradPopulationContract.F: lattice, GradPopulationContract.G: lattice},
        )

    @classmethod
    def from_contracts(
        cls,
        primary: Lattice,
        by_contract: Mapping[GradPopulationContract, Lattice],
    ) -> PopulationLatticeMap:
        """
        Bind one lattice to each Grad contract.

        Args:
            primary: The lattice that owns the geometry and the Grad-``f``.
            by_contract: The lattice of each Grad contract. Each lattice must have the
                dimension of ``primary``.

        Returns:
            The map of the contracts.

        Raises:
            ValueError: If a lattice has another dimension than ``primary``.
        """
        table = dict(by_contract)
        primary_dim = primary.D
        for contract, lat in table.items():
            if lat.D != primary_dim:
                raise ValueError(
                    f"population_lattices[{contract!r}].D={lat.D} must match "
                    f"primary lattice D={primary_dim}"
                )
        return cls(primary=primary, by_contract=table)

    def for_contract(self, contract: GradPopulationContract) -> Lattice:
        """
        Return the lattice of a Grad moment contract, ``f`` or ``g``.

        Args:
            contract: The Grad contract of the population.

        Returns:
            The lattice bound to the contract, or ``primary`` if the contract has none.
        """
        lat = self.by_contract.get(contract)
        if lat is not None:
            return lat
        return self.primary

    @property
    def is_single(self) -> bool:
        """Whether ``f`` and ``g`` share the same lattice instance."""
        return self.for_contract(GradPopulationContract.F) is self.for_contract(
            GradPopulationContract.G
        )
