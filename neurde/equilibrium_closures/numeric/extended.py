# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define Extended, the extended equilibrium of a product lattice.

The equilibrium has a three-node factor for each axis. It serves a mass population and
an energy population.

The file holds one equilibrium. ``plugins.py`` loads it, so a new closure adds a file
and does not edit a switch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.closure import ExtendedClosure
from neurde.equilibrium_closures.base_equilibrium import (
    BaseEquilibrium,
)
from neurde.equilibrium_closures.registry import register_equilibrium
from neurde.fields import Fields
from neurde.physics_schemes.compressible_fluids.parameters import (
    CompressibleFluidsPhysicsParameters,
)
from neurde.utils.newton.warm_start import BULK, LambdaWarmStart

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


@register_equilibrium("extended")
class Extended(BaseEquilibrium[ExtendedClosure]):
    """
    The extended equilibrium of a product lattice.

    The equilibrium is the product over the axes of one three-node factor for a mass
    population (:meth:`mass_product_form`). Its operator form serves an energy
    population (:meth:`energy_product_form`).

    Args:
        population_label: Label of the population that the equilibrium belongs to.
        model_config: The extended closure config.
        lattice_config: Config that the constructor builds the lattice from when
            *lattice* is ``None``.
        lattice: A built lattice to share. ``None`` builds one from *lattice_config*.
        logger: The process logger.
        context: The run's context.
        equilibrium_key: Key in ``fields.dists`` that ``equilibrium`` writes. ``None``
            selects ``{label}eq``.

    Attributes:
        cell_local: True. The equilibrium of a cell depends on the observables of that cell
            alone.
        reads: The observables the equilibrium reads: ``density``, ``velocity`` and
            ``temperature``.
        carries_energy: Whether the population is the energy population of the physics.

    Raises:
        ValueError: If the links of the lattice are not the tensor product of
            ``{-1, 0, 1}``.

    References:
        - [@Saadat2019, Eq. 13].
        - [@Prasianakis2007].
    """

    cell_local = True
    reads = frozenset({"density", "velocity", "temperature"})

    def __init__(
        self,
        population_label: str,
        model_config: ExtendedClosure,
        lattice_config: LatticeConfig,
        lattice: Lattice | None = None,
        *,
        logger: NeurdeProcessLog,
        context: NeurdeContext,
        equilibrium_key: str | None = None,
    ) -> None:
        super().__init__(
            population_label=population_label,
            model_config=model_config,
            lattice_config=lattice_config,
            lattice=lattice,
            logger=logger,
            context=context,
            equilibrium_key=equilibrium_key,
        )
        if not self.lattice.is_three_point_product:
            raise ValueError(
                "the extended equilibrium is a product of one three-node factor per "
                "axis, so it needs links that are the tensor product of {-1, 0, 1} "
                f"(D1Q3, D2Q9, D3Q27); {self.lattice.name} is not"
            )
        model = self.context.physics_cls.populations
        self.carries_energy = model.named(population_label).label == model.energy_label

    def equilibrium(
        self, fields: Fields, *, warm_start: str | LambdaWarmStart | None = BULK
    ) -> None:
        """
        Write the product form of the population: its mass, or its energy.

        Args:
            fields: The carrier. The method reads its observables and writes its
                populations in place.
            warm_start: Ignored. A closed form has no solve.
        """
        del warm_start
        if self.carries_energy:
            self.energy_product_form(fields)
        else:
            self.mass_product_form(fields)

    def axis_factors(self, fields: Fields, thermal: torch.Tensor) -> list[torch.Tensor]:
        """
        Return the three-node factor of each axis, on the nodes.

        Let ``v`` be the velocity in the frame of the lattice. The values of the factor
        at ``c = 0, +1, -1`` are ``1 - (v^2 + RT)``, ``(v + v^2 + RT) / 2`` and
        ``(-v + v^2 + RT) / 2``. They are the moments ``1, v, v^2 + RT`` of the
        Maxwellian. The extended equilibrium is the product of these factors over the
        axes [@Saadat2021, Eq. 20]. The links index the factor by their entry, and
        ``-1`` reads the last one.

        Args:
            fields: The carrier. The method reads its velocity.
            thermal: The ``R T`` of the formula, shape ``(B, 1, *spatial)``. The mass
                form passes the temperature itself.

        Returns:
            One tensor per axis, each of shape ``(B, Q, *spatial)``.
        """
        v = self.equilibrium_velocity(fields)
        v_sq = v * v
        phi = torch.stack(
            (
                1 - (v_sq + thermal),
                (v + v_sq + thermal) * 0.5,
                (-v + v_sq + thermal) * 0.5,
            ),
            dim=1,
        )
        units = self.lattice.integer_links.to(device=v.device, dtype=torch.long)
        return [phi[:, units[:, a], a] for a in range(units.shape[1])]

    def mass_product_form(self, fields: Fields) -> None:
        """
        Write ``rho`` times the product of the axes' factors, the mass population.

        Args:
            fields: The carrier. The method reads its observables and writes its
                populations in place.
        """
        observables = fields.observables
        product = observables["density"]
        for factor in self.axis_factors(fields, observables["temperature"]):
            product = product * factor
        fields.dists[self.equilibrium_key] = product

    def energy_product_form(self, fields: Fields) -> None:
        """
        Write the equilibrium of an energy population on the nodes of a product lattice.

        The equilibrium is the operator product form of [@Saadat2021, Eqs. 36-42]::

            G_i = 2 rho prod_a Psi_{c_ia}(O_a, O_a^2) E

        Here ``O_a = v_a + R T d / d v_a`` acts on the energy ``E = C_v T + |u|^2 / 2``.
        The factor 2 is the doubled energy of ``G``.

        The equilibrium carries every moment ``G_lmn = 2 rho O_x^l O_y^m O_z^n E`` of
        the nodes with ``l, m, n <= 2``. These are the energy, its flux and the flux of
        the energy flux ``R = (H + u^2 / 2) P + p u u`` [@Saadat2021, Eq. 38]. The flux
        of the energy flux sets the thermal conductivity.

        ``E`` is a sum of ``C_v T`` and the ``|u|^2 / 2`` of each axis. So the product
        is ``C_v T prod_a phi_a + sum_a chi_a prod_{b != a} phi_b``. Here ``phi`` is the
        factor of the product form of the mass population, with the moments ``O^l 1``.
        ``chi`` is the factor of the moments ``O^l (u_a^2 / 2)``, with
        ``u_a = v_a + s_a`` the lab velocity.

        The form is closed, so it has no solve and no positivity. The populations are
        signed where the gas is cold and fast (``T + v^2 > 1``).

        Args:
            fields: The carrier. The method reads its observables and writes its
                populations in place.
        """
        observables = fields.observables
        parameters = self.context.physics_parameters_as(
            CompressibleFluidsPhysicsParameters,
            reader="the extended energy equilibrium",
        )
        r_specific = self.sampled_parameter(fields, "R_specific", parameters.R_specific)
        heat_capacity = self.sampled_parameter(fields, "Cv", parameters.Cv)
        thermal = r_specific * observables["temperature"]
        heat = heat_capacity * observables["temperature"]
        v = self.equilibrium_velocity(fields)
        lab = observables["velocity"]
        nu_0 = 0.5 * lab**2
        nu_1 = v * nu_0 + thermal * lab
        nu_2 = v * nu_1 + thermal * (nu_0 + v * lab + thermal)
        chi = torch.stack(
            (nu_0 - nu_2, 0.5 * (nu_2 + nu_1), 0.5 * (nu_2 - nu_1)), dim=1
        )
        units = self.lattice.integer_links.to(device=v.device, dtype=torch.long)
        phis = self.axis_factors(fields, thermal)
        chis = [chi[:, units[:, a], a] for a in range(len(phis))]
        product = torch.ones_like(phis[0])
        for factor in phis:
            product = product * factor
        total = heat * product
        for a, along in enumerate(chis):
            for b, factor in enumerate(phis):
                if b != a:
                    along = along * factor
            total = total + along
        fields.dists[self.equilibrium_key] = 2.0 * observables["density"] * total
