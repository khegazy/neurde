# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define Levermore, the maximum-entropy equilibrium of the energy ``G`` population.

The file is separate from ``levermore_isothermal.py`` because the two closures differ in
their moments and their weights. ``maxent.py`` holds the solve that both share, with its
bookkeeping.

``G_eq`` has the weights of the temperature. It reproduces ``sum_q G_q = 2 rho E`` and
``sum_q G_q c_q = 2 rho H u``. Here ``E = Cv T + |u|^2 / 2`` is the specific energy and
``H = E + R T`` is the ideal-gas enthalpy [@Saadat2019, Eqs. 11-12].
"""

from __future__ import annotations

from collections.abc import Mapping
from math import prod
from typing import override

import torch

from neurde.config.components.closure import LevermoreClosure
from neurde.equilibrium_closures.numeric.maxent import (
    MaxentEquilibrium,
    MaxentProblem,
)
from neurde.equilibrium_closures.numeric.maxent_solve import flatten_log_weights
from neurde.equilibrium_closures.registry import register_equilibrium
from neurde.fields import Fields
from neurde.physics_schemes.compressible_fluids.parameters import (
    CompressibleFluidsPhysicsParameters,
)
from neurde.utils.cell_set import CellSet
from neurde.utils.newton.warm_start import BULK


@register_equilibrium("levermore")
class Levermore(MaxentEquilibrium[LevermoreClosure]):
    """
    The Levermore (maximum-entropy BGK) equilibrium of the compressible gas.

    The class gives the moments, the energy and the enthalpy flux, and the weights of
    the temperature.
    :class:`~neurde.equilibrium_closures.numeric.maxent.MaxentEquilibrium` holds the
    solve.

    Attributes:
        reads: The observables the equilibrium reads: ``density``, ``velocity`` and
            ``temperature``.
        tag: The closure's name in the flop tags and the step statistics.
    """

    reads = frozenset({"density", "velocity", "temperature"})
    tag = "levermore"

    def specific_energy(
        self,
        temperature: torch.Tensor,
        velocity_sq: torch.Tensor,
        heat_capacity: torch.Tensor,
    ) -> torch.Tensor:
        """
        Return the specific energy ``Cv T + |u|^2 / 2``.

        Args:
            temperature: The temperature, any shape.
            velocity_sq: The squared speed ``|u|^2``, same shape as *temperature*.
            heat_capacity: The heat capacity ``Cv``, a scalar or broadcast to
                *temperature*.

        Returns:
            The specific energy, same shape as *temperature*.
        """
        return temperature * heat_capacity + 0.5 * velocity_sq

    def gas_parameters(self) -> CompressibleFluidsPhysicsParameters:
        """
        Return the parameters of the gas in the current units of the context.

        The method reads them at call time and not at construction. Entering the lattice
        frame replaces the parameters of the context at each forward, so the method sees
        the lattice-frame value. A snapshot taken at construction would freeze the
        physical-frame ``Cv``. It differs whenever the physical ``R_specific`` is not 1.

        Returns:
            The parameters.
        """
        return self.context.physics_parameters_as(
            CompressibleFluidsPhysicsParameters, reader="the Levermore equilibrium"
        )

    def zeroth_moment_at_cells(
        self,
        observables: Mapping[str, torch.Tensor],
        cells: CellSet,
        *,
        like: Fields | None,
        region: str | None = BULK,
        context: str,
    ) -> torch.Tensor:
        """
        Return ``rho * 2 * (Cv T + |u|^2 / 2)``, the channel sum of the equilibrium.

        The solve fixes the zeroth multiplier so that the channels sum to exactly the
        target's sum. So the method reads the sum off the observables.

        Args:
            observables: The observables of the whole grid, by name.
            cells: The cells to sum on.
            like: Ignored.
            region: Ignored.
            context: Ignored.

        Returns:
            The channel sum, shape ``(B, 1, n)``, with ``n`` the number of cells.
        """
        del like, region, context
        cell_observables = cells.gather_observables(observables)
        velocity_sq = cell_observables["velocity"].square().sum(dim=1, keepdim=True)
        energy = self.specific_energy(
            self.numeric.clamp_floor(cell_observables["temperature"]),
            velocity_sq,
            self.numeric.tensor(self.gas_parameters().Cv),
        )
        zeroth = self.numeric.clamp_floor(cell_observables["density"]) * 2.0 * energy
        return zeroth.reshape(zeroth.shape[0], 1, cells.index.numel())

    @override
    def problem(self, fields: Fields) -> MaxentProblem:
        observables = fields.observables
        temperature = self.numeric.clamp_floor(observables["temperature"])
        density = self.numeric.clamp_floor(observables["density"])
        velocity = observables["velocity"]

        gas = self.gas_parameters()
        heat_capacity = self.sampled_parameter(fields, "Cv", gas.Cv)
        r_specific = self.sampled_parameter(fields, "R_specific", gas.R_specific)

        batch_size = density.shape[0]
        spatial_shape = tuple(density.shape[2:])
        num_cells = batch_size * prod(spatial_shape)
        dims = self.context.grid.D

        density_flat = density.reshape(num_cells)
        velocity_flat = torch.movedim(velocity, 1, -1).reshape(num_cells, dims)
        temperature_flat = temperature.reshape(num_cells)
        heat_capacity_flat = torch.broadcast_to(heat_capacity, density.shape).reshape(
            num_cells
        )
        r_specific_flat = torch.broadcast_to(r_specific, density.shape).reshape(
            num_cells
        )

        velocity_sq = (velocity_flat.square()).sum(dim=1)
        energy = self.specific_energy(temperature_flat, velocity_sq, heat_capacity_flat)
        enthalpy = energy + r_specific_flat * temperature_flat

        target = torch.cat(
            [
                (2.0 * energy).unsqueeze(1),
                2.0 * velocity_flat * enthalpy.unsqueeze(1),
            ],
            dim=1,
        )

        w = self.lattice.weights(temperature)
        log_w = torch.log(self.numeric.clamp_floor(w))
        return MaxentProblem(
            target=target,
            log_w=flatten_log_weights(
                log_w,
                batch_size=batch_size,
                spatial_shape=spatial_shape,
                num_cells=num_cells,
                q=self.lattice.Q,
            ),
            density=density_flat,
            batch_size=batch_size,
            spatial_shape=spatial_shape,
        )
