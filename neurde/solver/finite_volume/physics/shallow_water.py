# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the shallow-water physics for the finite-volume solver.

The population is the height ft.

The module is separate from the shared physics because the finite-volume step is the
solver's: the solver layer owns the class and ``neurde.physics_schemes.load_plugins``
imports it so that ``@register_physics_family`` runs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, ClassVar, override

from torch import Tensor

from neurde.config.components.closure import GradClosure
from neurde.config.physics.shallow_water import (
    ShallowWaterParameters,
)
from neurde.kinetic.contracts import GradPopulationContract
from neurde.kinetic.moments import Moment, Term
from neurde.kinetic.populations import (
    FiniteVolumePopulation,
    FiniteVolumePopulationModel,
)
from neurde.physics_schemes.registry import register_physics_family
from neurde.physics_schemes.shallow_water.parameters import (
    ShallowWaterPhysicsParameters,
)
from neurde.physics_schemes.shallow_water.physics import ShallowWater
from neurde.solver.finite_volume.physics.base import FiniteVolumePhysics

if TYPE_CHECKING:
    from neurde.config.run_models import SolverRunConfig


@register_physics_family("finite_volume")
class FiniteVolumeShallowWater(
    FiniteVolumePhysics[ShallowWaterPhysicsParameters], ShallowWater
):
    """
    The shallow-water physics as the finite-volume solver steps it.

    The class declares the populations of the finite-volume step and the checks of its
    case. The shared class holds the rest.
    """

    populations: ClassVar[FiniteVolumePopulationModel] = FiniteVolumePopulationModel(
        (
            FiniteVolumePopulation(
                "ft",
                grad_contract=GradPopulationContract.F,
                equilibrium_closure=GradClosure(type="grad"),
            ),
        ),
        (
            Moment("height", Term("ft", 0)),
            Moment("momentum_density", Term("ft", 1)),
        ),
        mass_label="ft",
    )

    @classmethod
    @override
    def validate_run(cls, run_cfg: SolverRunConfig) -> None:
        """
        Require the hydrostatic pressure split for the finite-volume step.

        The finite-volume step carries the whole hydrostatic pressure in the temperature of the
        frame, ``T = g h / 2``. The split that leaves ``P - P0`` to a force (``lattice``, Case A)
        belongs to the LBM. A physical unit system must also state its temperature scale as
        ``length^2 / time^2``.

        Args:
            run_cfg: The composed run config.

        Raises:
            ValueError: If a finite-volume run does not use ``pressure_split: hydrostatic``.
            ValueError: If a finite-volume run in a physical unit system does not state its temperature scale
                as ``length^2 / time^2``.
        """
        parameters = run_cfg.simulation.physics.parameters
        if (
            isinstance(parameters, ShallowWaterParameters)
            and parameters.pressure_split != "hydrostatic"
        ):
            raise ValueError(
                "shallow_water on the finite-volume step needs pressure_split: "
                "hydrostatic (the whole pressure g h^2 / 2 is the frame's "
                f"temperature g h / 2); got {parameters.pressure_split!r}"
            )
        units = run_cfg.simulation.units
        system = units if isinstance(units, str) else units.system
        if system in ("lattice", "none"):
            return
        scales = None if isinstance(units, str) else units.characteristic_scales
        if (
            scales is None
            or scales.length is None
            or scales.time is None
            or not math.isclose(scales.temperature, scales.length**2 / scales.time**2)
        ):
            raise ValueError(
                f"shallow_water on the finite-volume step in units: {system} "
                "states its temperature scale as length^2 / time^2 (characteristic_scales."
                "length, .time and .temperature), so that R = 1 and the frame's "
                "temperature g h / 2 converts as the speed squared it is"
            )

    @override
    def get_frame_temperature(self, observables: Mapping[str, Tensor]) -> Tensor:
        """
        Return ``p / (R h) = g h / 2``, the pressure per unit depth.

        The velocity nodes of the finite-volume step are scaled with this temperature.

        Args:
            observables: The observables of the state. The method reads ``height``.

        Returns:
            The frame temperature.
        """
        height = self.numeric.clamp_floor(observables["height"])
        return self.get_hydrostatic_pressure(height) / (self.gas_constant * height)
