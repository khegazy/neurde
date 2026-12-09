# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define LevermoreIsothermal, the isothermal maximum-entropy equilibrium.

The file is separate from ``levermore.py`` because the two closures differ in their
moments and their weights. ``maxent.py`` holds the solve that both share, with its
bookkeeping.

The closure serves D2Q9 and DdQ lattices. The equilibrium is ``f_eq = w * exp(lambda . basis)`` with ``basis = [1, c_x, c_y, ...]``. Its multipliers satisfy the moment constraints exactly::

    sum_q f_eq_q       = rho
    sum_q f_eq_q c_q   = rho * u

Unlike the compressible Levermore equilibrium, this closure is isothermal. It enforces
only mass and momentum, with no energy constraint.
"""

from __future__ import annotations

from math import prod
from typing import TYPE_CHECKING, override

import torch

from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.closure import LevermoreIsothermalClosure
from neurde.equilibrium_closures.numeric.maxent import (
    MaxentEquilibrium,
    MaxentProblem,
)
from neurde.equilibrium_closures.registry import register_equilibrium
from neurde.fields import Fields

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


@register_equilibrium("levermore_isothermal")
class LevermoreIsothermal(MaxentEquilibrium[LevermoreIsothermalClosure]):
    """
    The isothermal Levermore (maximum-entropy BGK) equilibrium of mass and momentum.

    The class uses the static lattice weights.

    Args:
        population_label: Label of the population that the equilibrium belongs to.
        model_config: The isothermal Levermore closure config.
        lattice_config: Config that the constructor builds the lattice from when
            *lattice* is ``None``.
        lattice: A built lattice to share. ``None`` builds one from *lattice_config*.
        logger: The process logger.
        context: The run's context.
        equilibrium_key: Key in ``fields.dists`` that ``equilibrium`` writes. ``None``
            selects ``{label}eq``.

    Attributes:
        reads: The observables the equilibrium reads: ``density`` and ``velocity``.
        tag: The closure's name in the flop tags and the step statistics.
    """

    reads = frozenset({"density", "velocity"})
    tag = "levermore_isothermal"

    _log_w: torch.Tensor

    def __init__(
        self,
        population_label: str,
        model_config: LevermoreIsothermalClosure,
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
        self.register_buffer(
            "_log_w", torch.log(self.numeric.tensor(self.lattice.static_weights))
        )

    @override
    def problem(self, fields: Fields) -> MaxentProblem:
        density = fields.observables.get("density")
        if density is None:
            raise KeyError("levermore_isothermal requires observables['density'].")
        velocity = fields.observables.get("velocity")
        if velocity is None:
            raise KeyError("levermore_isothermal requires observables['velocity'].")
        # The unit-link frame, not `equilibrium_velocity`: this closure's basis is the
        # lab links, so it handles a lattice shift itself and the shift must not be
        # taken off twice.
        velocity = self.context.grid.link_frame.in_unit_links(velocity)

        batch_size = density.shape[0]
        spatial_shape = tuple(density.shape[2:])
        num_cells = batch_size * prod(spatial_shape)
        velocity_flat = torch.movedim(velocity, 1, -1).reshape(
            num_cells, self.context.grid.D
        )
        return MaxentProblem(
            target=torch.cat(
                [torch.ones_like(velocity_flat[:, :1]), velocity_flat], dim=1
            ),
            log_w=self._log_w.to(device=density.device, dtype=density.dtype),
            density=self.numeric.clamp_floor(density).reshape(num_cells),
            batch_size=batch_size,
            spatial_shape=spatial_shape,
        )
