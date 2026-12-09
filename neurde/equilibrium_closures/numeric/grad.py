# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define GradEquilibrium, the Maxwellian of a cell's observables on the lattice's nodes.

It serves the gas populations of the finite-volume solver. The Grad expansion of the
Maxwellian is projected onto the nodes of the lattice.

The registry loads one equilibrium per file. The finite-volume solver imports the class
by name to set its gauge and to ask for its rollout check.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, override

import torch

from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.closure import GradClosure
from neurde.equilibrium_closures.base_equilibrium import (
    BaseEquilibrium,
)
from neurde.equilibrium_closures.registry import register_equilibrium
from neurde.fields import Fields
from neurde.kinetic.equilibria import nontranslational_capacity
from neurde.kinetic.gauge import FixedGauge, Gauge
from neurde.kinetic.polynomials.hermite.basis import maxwellian_raw_moments
from neurde.kinetic.polynomials.hermite.grad import (
    contract_exponents,
    populations_from_raw_moments,
)
from neurde.kinetic.populations import FiniteVolumePopulationModel
from neurde.physics_schemes.compressible_fluids.parameters import (
    CompressibleFluidsPhysicsParameters,
)
from neurde.units.validation import CheckResult
from neurde.utils.newton.warm_start import BULK

if TYPE_CHECKING:
    from torch import Tensor

    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog
    from neurde.utils.newton.warm_start import LambdaWarmStart


TEMPERATURE_WINDOW: Final = (0.2, 1.5)
"""
The temperature window in which a gas on the nodes of the lattice is well resolved.

The temperatures are in units of the reference temperature of the lattice. The Sod tube
measured the window (``docs/finite-volume/solver.qmd``). The density error is 3 to 4e-3
with every cell between 0.2 and 1.2. It is 5 times that with the left gas at 0.15 (cells
down to 0.02) or at 2 (cells up to 3.2). The bounds are where the tube was last that
good. They are not an error bound.
"""


@register_equilibrium("grad")
class GradEquilibrium(BaseEquilibrium[GradClosure]):
    """
    The Maxwellian of the observables of a cell, as its population nodes carry it.

    The nodes are the lattice's own, and the velocity and the temperature are in the
    moments. The population is the Grad expansion of the Maxwellian of ``rho`` for
    ``mass`` or ``(C_v - D/2) rho T`` for ``energy``. The expansion carries the moments
    to which the population is held, order 3 for ``f`` and order 2 for ``g``. So the
    equilibrium has the density, the momentum and the pressure tensor of the Maxwellian.
    It also has the energy flux that ``f`` and ``g`` carry between them.

    A Grad expansion is not positive. It has negative populations where the temperature
    is far from the reference temperature of the lattice, or where the flow is fast.

    Args:
        population_label: Label of the population that the equilibrium belongs to.
        model_config: The grad closure config. Its ``quantity`` is ``mass`` or
            ``energy``.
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
        mass: Name of the mass observable of the population model.
        contract: The grad contract of the population. It sets the moment order of the
            expansion.
        gauge: The frame in which the population is held.
        reads: The observables the equilibrium reads. The gauge sets them.

    References:
        - [@Kallikounis2022, Sec. II B, Eqs. 10-11]: the equilibrium moments.
        - [@Hosseini2024, Eq. 9c]: the energy population is the nontranslational split.
    """

    cell_local = True

    def __init__(
        self,
        population_label: str,
        model_config: GradClosure,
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
        model = self.context.physics_cls.populations
        assert isinstance(model, FiniteVolumePopulationModel)
        self.mass = model.mass_observable
        self.contract = model.named(population_label).grad_contract
        self.use_gauge(FixedGauge(self.lattice.reference_temperature))

    @override
    def use_gauge(self, gauge: Gauge) -> None:
        """
        Hold the population in the frame of a gauge.

        Args:
            gauge: The frame of the population.
        """
        self.gauge = gauge
        self.reads = frozenset({self.mass, "velocity", "temperature"})

    def rollout_check(self, fields: Fields, fluid: Tensor | None) -> CheckResult | None:
        """
        Check the temperature of the fluid cells against :data:`TEMPERATURE_WINDOW`.

        The check compares the range of the temperature with the reference temperature
        of the lattice. It warns and does not fail. It returns ``None`` for the energy
        population, whose temperature is the temperature of the mass population.

        Args:
            fields: The carrier. The method reads its ``temperature`` observable.
            fluid: The solver's mask of the cells that hold fluid. ``None`` selects all
                cells.

        Returns:
            The check result, ``WARN`` or ``PASS``, or ``None`` when the check does not
            apply.
        """
        gauge = self.gauge
        if not isinstance(gauge, FixedGauge) or self.model_config.role != "mass":
            return None
        temperature = fields.observables["temperature"]
        if fluid is not None:
            temperature = temperature[:, :, fluid.to(temperature.device)]
        theta = gauge.reference_temperature
        low, high = (
            torch.stack((temperature.amin(), temperature.amax())) / theta
        ).tolist()
        lowest, highest = TEMPERATURE_WINDOW
        outside = low < lowest or high > highest
        return CheckResult(
            "fixed-gauge temperature",
            "WARN" if outside else "PASS",
            low if low < lowest else high,
            f"({lowest:g} to {highest:g} of theta)",
            f"the temperature spans {low:.3g} to {high:.3g} of the lattice's reference "
            f"temperature {theta:g}, where the gas on the lattice's own nodes is "
            "resolved less well",
            remediation=(
                "state the pressure (the gravity of a layer of water) on the scale of "
                "the lattice's reference temperature"
            ),
        )

    def equilibrium(
        self, fields: Fields, *, warm_start: str | LambdaWarmStart | None = BULK
    ) -> None:
        """
        Write the Maxwellian of the observables to ``fields.dists``.

        Args:
            fields: The carrier. The method reads its observables and writes its
                populations in place.
            warm_start: Ignored. A closed form has no solve.
        """
        del warm_start
        observables = fields.observables
        density = observables[self.mass]
        if self.model_config.role == "mass":
            amount = density
        else:
            parameters = self.context.physics_parameters_as(
                CompressibleFluidsPhysicsParameters,
                reader="the energy equilibrium",
            )
            capacity = nontranslational_capacity(
                self.sampled_parameter(fields, "Cv", parameters.Cv),
                float(self.lattice.D),
            )
            amount = capacity * density * observables["temperature"]
        velocity = observables["velocity"]
        temperature = observables["temperature"]
        exponents, order = contract_exponents(self.lattice.D, self.contract)
        fields.dists[self.equilibrium_key] = populations_from_raw_moments(
            maxwellian_raw_moments(amount, velocity, temperature, exponents),
            self.lattice,
            self.gauge.frame(velocity, temperature),
            exponents=exponents,
            max_order=order,
            like=amount.new_zeros(amount.shape[0], self.lattice.Q, *amount.shape[2:]),
        )
