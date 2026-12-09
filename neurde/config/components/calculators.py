# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the calculator configs: the derived fields a case or a model asks for by name.

A case, a learned model or a physics asks for them by name, for example ``neq``,
``vorticity`` or ``departure_moments``. This file is separate because
:mod:`neurde.calculators` registers one class for each tag here, and the closure and
stabilizer configs name a calculator through ``DistRef``.

Each calculator has one model, told apart by ``type``. The models are the entries of
:data:`CALCULATOR_CONFIGS`: a calculator of a project registers its own there, beside
its class in ``register_calculator``. The ``variations`` of a calculator list the
outputs it is asked for. Each is a ``Literal`` of what that calculator can emit, so an
unknown or misplaced name fails when the config is read. A contract test keeps the
registry and these tags in step.
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    SerializeAsAny,
)

from neurde.config.variants import Variants

type Reduction = Literal["abs", "L1", "L2"]
"""Reductions of a field: its absolute value, and its L1 / L2 norm over components."""

type MatrixReduction = Literal["abs", "L1", "L2", "trace", "deviatoric"]
"""A matrix field's reductions: the above, its trace and its trace-free part."""

type MomentOutput = Literal["rms", "m3", "m4", "m5"]
"""A departure moment: the size ``rms`` and the standardized third to fifth moments."""


class CalculatorConfig(BaseModel):
    """
    The base of every calculator config.

    Each subclass declares its own ``type`` tag.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # The tag that names this calculator in a case. It selects the model in
    # `CALCULATOR_CONFIGS` and the class in the registry.
    type: str

    # Whether the calculator takes a spatial derivative of its host, so that it needs a
    # host with a grid. A stabilizer has none. A subclass that differentiates sets
    # it.
    differentiates: ClassVar[bool] = False


CALCULATOR_CONFIGS = Variants("calculator", CalculatorConfig)
"""The models of a calculator block by ``type``: a calculator registers its own."""


class PopulationConfig(CalculatorConfig):
    """A calculator of a population ``dist_label`` and its equilibrium."""

    # The label of the population the calculator reads, such as `F`. A calculator that
    # needs its equilibrium reads the population `<label>eq`. A composite built with a
    # `dist_label` replaces it.
    dist_label: str = "F"


@CALCULATOR_CONFIGS.register
class NeqConfig(PopulationConfig):
    """
    The departure ``F - Feq`` of a population from its equilibrium.

    The output is named after the population, not after the tag: ``<dist_label>neq``,
    which is ``Fneq`` for the default ``F``. A reduction is ``<dist_label>neq_<reduction>``,
    such as ``Fneq_L2``.
    """

    # The tag of this calculator, as above.
    type: Literal["neq"] = "neq"
    # The reductions to emit, one output `<dist_label>neq_<reduction>` each. An empty
    # list emits the field itself, `<dist_label>neq`.
    variations: list[Reduction] = []


@CALCULATOR_CONFIGS.register
class DepartureMomentsConfig(PopulationConfig):
    """Size and shape of the relative departure from equilibrium, one channel each."""

    # The tag of this calculator, as above.
    type: Literal["departure_moments"] = "departure_moments"
    # The outputs to emit, one scalar `<label>_<name>` each: the size `rms` and the
    # standardized moments `m3` to `m5`. An empty list emits none.
    variations: list[MomentOutput] = ["rms", "m3", "m4", "m5"]


@CALCULATOR_CONFIGS.register
class HellingerConfig(PopulationConfig):
    """The Hellinger distance between a population and its equilibrium."""

    # The tag of this calculator, as above.
    type: Literal["hellinger"] = "hellinger"
    # The reductions to emit, as for `neq`.
    variations: list[Reduction] = []


@CALCULATOR_CONFIGS.register
class HfunctionConfig(PopulationConfig):
    """The Boltzmann H of a population."""

    # The tag of this calculator, as above.
    type: Literal["h_function"] = "h_function"
    # The reductions to emit, as for `neq`.
    variations: list[Reduction] = []


@CALCULATOR_CONFIGS.register
class MomentumFluxTensorConfig(PopulationConfig):
    """The momentum flux of the non-equilibrium part of a population."""

    # The tag of this calculator, as above.
    type: Literal["momentum_flux_tensor"] = "momentum_flux_tensor"
    # The reductions to emit, as for `neq`, and also `trace` and the trace-free
    # `deviatoric` part.
    variations: list[MatrixReduction] = []


@CALCULATOR_CONFIGS.register
class MachConfig(CalculatorConfig):
    """The local Mach number."""

    # The tag of this calculator, as above.
    type: Literal["mach"] = "mach"
    # The reductions to emit, as for `neq`.
    variations: list[Reduction] = []


@CALCULATOR_CONFIGS.register
class VorticityConfig(CalculatorConfig):
    """The curl of the velocity, by the host's spatial derivative."""

    # The tag of this calculator, as above.
    type: Literal["vorticity"] = "vorticity"
    differentiates = True
    # The reductions to emit, as for `neq`.
    variations: list[Reduction] = []


@CALCULATOR_CONFIGS.register
class CurrentDensityConfig(CalculatorConfig):
    """The curl of the magnetic field, by the host's spatial derivative."""

    # The tag of this calculator, as above.
    type: Literal["current"] = "current"
    differentiates = True
    # The reductions to emit, as for `neq`.
    variations: list[Reduction] = []


@CALCULATOR_CONFIGS.register
class DilatationConfig(CalculatorConfig):
    """The divergence of the velocity, by the host's spatial derivative."""

    # The tag of this calculator, as above.
    type: Literal["dilatation"] = "dilatation"
    differentiates = True
    # The reductions to emit, as for `neq`.
    variations: list[Reduction] = []


@CALCULATOR_CONFIGS.register
class PorosityGradientConfig(CalculatorConfig):
    """
    The size of the porosity gradient, ``|grad eps|``, in each cell.

    The host's spatial derivative computes it. It shows where the medium changes from
    open to packed.
    """

    # The tag of this calculator, as above.
    type: Literal["porosity_gradient"] = "porosity_gradient"
    differentiates = True
    # The reductions to emit, as for `neq`.
    variations: list[Reduction] = []


@CALCULATOR_CONFIGS.register
class PermeabilityConfig(CalculatorConfig):
    """The Kozeny-Carman shape factor of the permeability, ``eps^3 / (1 - eps)^2``."""

    # The tag of this calculator, as above.
    type: Literal["permeability"] = "permeability"
    open_cutoff: float = Field(default=1e-3, gt=0.0, lt=1.0)
    """
    The floor of the solid fraction ``1 - eps``.

    The factor diverges in open fluid. A cell that is open to within the cutoff has a
    finite permeability. The cutoff is an algorithm threshold and not a dtype guard.
    """
    # The reductions to emit, as for `neq`.
    variations: list[Reduction] = []


@CALCULATOR_CONFIGS.register
class MhdRegimeConfig(CalculatorConfig):
    """
    The local sonic Mach number, Alfvén Mach number and plasma beta in each cell.

    The calculator serves a compressible MHD flow. The three numbers say how fast, how
    magnetized and how hot the plasma is.
    """

    # The tag of this calculator, as above.
    type: Literal["mhd_regime"] = "mhd_regime"


@CALCULATOR_CONFIGS.register
class MagneticFieldGradientsConfig(CalculatorConfig):
    """
    The current and the divergence of the magnetic field.

    Both come from the host's derivative of the field.
    """

    # The tag of this calculator, as above.
    type: Literal["mhd_b_gradients"] = "mhd_b_gradients"
    differentiates = True


AnyCalculatorConfig = Annotated[
    SerializeAsAny[CalculatorConfig], BeforeValidator(CALCULATOR_CONFIGS.validate)
]
"""A calculator config: the model that its ``type`` selects in
:data:`CALCULATOR_CONFIGS`, which the built-in ones fill and a plugin adds to."""

type DistRef = Annotated[str | AnyCalculatorConfig, Field(union_mode="left_to_right")]
"""A population reference: a plain string like ``"F"`` (a stored population, or a
calculator named by its tag with its defaults) or a configured calculator.

A string is tried first, so it never reaches the validator of the calculator block."""
