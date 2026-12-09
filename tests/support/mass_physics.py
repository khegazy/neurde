# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A physics whose conserved density is named ``mass``: what a solver that asks its physics
for the name runs and one that assumes ``density`` does not.

It is the weakly compressible isothermal fluid with the one observable renamed (the
populations, their moments, the observables recovered from them, the pressure laws), a real
physics in the registry for the length of a ``with`` block, taking the place of the
weakly compressible one under its type name so that its case composes unchanged.
"""

from __future__ import annotations

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar, override

import torch
from neurde.fields.variables.spec import VariableSpec, mesoscopic, observable
from neurde.kinetic.moments import Moment, Term
from neurde.kinetic.populations import FiniteVolumePopulationModel, LBMPopulationModel
from neurde.physics_schemes.weakly_compressible_isothermal_fluids.physics import (
    WeaklyCompressibleIsothermalFluids,
)
from neurde.solver.finite_volume.physics.weakly_compressible_isothermal_fluids import (
    FiniteVolumeWeaklyCompressibleIsothermalFluids,
)
from neurde.solver.lbm.physics.weakly_compressible_isothermal_fluids import (
    LBMWeaklyCompressibleIsothermalFluids,
)
from neurde.units.dimension import DENSITY, UnitDimension
from tests.support.physics import physics_registered_as
from torch import Tensor

if TYPE_CHECKING:
    pass

MASS = "mass"
"""The name of the conserved density of `MassIsothermal`."""


class MassIsothermal(WeaklyCompressibleIsothermalFluids):
    """The isothermal fluid with its density recorded as ``mass``."""

    @classmethod
    @override
    def unit_dimensions(cls, D: int) -> dict[str, UnitDimension | None]:
        return {**super().unit_dimensions(D), MASS: DENSITY}

    @classmethod
    @override
    def variables(cls, D: int) -> tuple[VariableSpec, ...]:
        owner = cls.__name__
        return (
            observable(MASS, D, owner=owner),
            observable("velocity", D, owner=owner, vector=True),
            observable("temperature", D, owner=owner),
            observable("pressure", D, owner=owner),
            mesoscopic("time_scale", owner=owner, record=True),
        )

    @override
    def get_pressure(self, observables: Mapping[str, Tensor]) -> Tensor:
        return super().get_pressure({"density": observables[MASS]})

    @override
    def get_observables(self, moments: Mapping[str, Tensor]) -> dict[str, Tensor]:
        mass = moments[MASS]
        return {
            MASS: mass,
            "velocity": moments["momentum_density"] / self.numeric.clamp_floor(mass),
            "temperature": self.constant_temperature(mass),
            "pressure": self.get_pressure({MASS: mass}),
        }


def _renamed[ModelT: LBMPopulationModel | FiniteVolumePopulationModel](
    model: ModelT,
) -> ModelT:
    """*model* with the moment of its mass population named ``mass``."""
    label = model.populations[0].label
    return replace(
        model,
        moments=(
            Moment(MASS, Term(label, 0)),
            Moment("momentum_density", Term(label, 1)),
        ),
    )


class MassIsothermalLBM(MassIsothermal, LBMWeaklyCompressibleIsothermalFluids):
    """`MassIsothermal` on the lattice."""

    populations: ClassVar[LBMPopulationModel] = _renamed(
        LBMWeaklyCompressibleIsothermalFluids.populations
    )

    @classmethod
    @override
    def variables(cls, D: int) -> tuple[VariableSpec, ...]:
        return (*cls.population_variables(D), *MassIsothermal.variables(D))


class MassIsothermalFiniteVolume(
    MassIsothermal, FiniteVolumeWeaklyCompressibleIsothermalFluids
):
    """`MassIsothermal` on the finite-volume step."""

    populations: ClassVar[FiniteVolumePopulationModel] = _renamed(
        FiniteVolumeWeaklyCompressibleIsothermalFluids.populations
    )


@contextmanager
def mass_named_physics() -> Generator[type[MassIsothermal]]:
    """`MassIsothermal` in the place of the weakly compressible physics: a case that
    composes ``weakly_compressible_isothermal_fluids`` builds it."""
    with physics_registered_as(
        "weakly_compressible_isothermal_fluids",
        MassIsothermal,
        MassIsothermalLBM,
        MassIsothermalFiniteVolume,
    ):
        yield MassIsothermal


def mass_uniform_state(like: Tensor) -> tuple[Tensor, Tensor]:
    """A uniform ``mass = 1`` and a shear velocity ``u_x = 0.05 sin(2 pi y / L)`` on the
    cells of *like* (``(1, 1, *cells)``): the observables a step has something to do with."""
    mass = torch.ones_like(like)
    axis = torch.linspace(0.0, 2.0 * torch.pi, like.shape[-1] + 1, dtype=like.dtype)[
        :-1
    ]
    velocity = torch.zeros(
        (like.shape[0], like.ndim - 2, *like.shape[2:]), dtype=like.dtype
    )
    velocity[:, 0] = 0.05 * torch.sin(axis).expand(like.shape[2:])
    return mass, velocity
