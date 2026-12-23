# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define ThresholdFilterConfig, the config of the filter ``threshold``.

It registers with ``FILTER_CONFIGS`` as ``threshold``. Its class is
:class:`~neurde.solver.lbm.collisions.filters.threshold.Threshold`.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import model_validator

from neurde.config.collisions.filters.base_filter import (
    FILTER_CONFIGS,
    FilterConfigBase,
)
from neurde.config.components.calculators import (
    AnyCalculatorConfig,
    CalculatorConfig,
    DistRef,
    PopulationConfig,
)


@FILTER_CONFIGS.register
class ThresholdFilterConfig(FilterConfigBase):
    """
    Select the cells where a variable, or a calculator applied to it, is at least ``cutoff``.

    The filter is built inside the collision's unit normalization, so the cutoff is in the
    solver's units.
    """

    # The tag that selects this class in ``FILTER_CONFIGS``.
    type: Literal["threshold"] = "threshold"
    # The variable that is compared, or that the calculator takes: a population, an
    # observable or a mesoscopic variable of the carrier.
    variable: str
    # The calculator applied to ``variable``, a calculator of a population. It emits one
    # scalar per cell, which ``cutoff`` bounds. ``None`` compares ``variable`` itself,
    # which must then have one channel.
    calculator: AnyCalculatorConfig | None = None
    # The value at or above which a cell is selected, in the unit of what is compared.
    cutoff: float

    @model_validator(mode="after")
    def _calculator_takes_the_variable(self) -> Self:
        """
        Refuse a calculator that takes a spatial derivative or does not take ``variable``.

        The filter runs inside the collision, which has no grid: a curl, a divergence or a
        gradient raises at the first step. The calculator reads the one population that
        ``variable`` names, so it is a population calculator whose ``dist_label`` is left
        unset; ``variable`` is the one place that names the input.

        Returns:
            The config itself.

        Raises:
            ValueError: If the calculator differentiates, is not a calculator of a
                population, or sets ``dist_label``.
        """
        calculator = self.calculator
        if calculator is None:
            return self
        if calculator.differentiates:
            raise ValueError(
                f"the filter calculator {calculator.type!r} takes a spatial derivative, "
                "and a collision has no grid to take it over: use a calculator of the "
                "populations, such as `neq` or `hellinger`"
            )
        if not isinstance(calculator, PopulationConfig):
            raise ValueError(
                f"the filter calculator {calculator.type!r} does not take a population: "
                "a threshold filter applies a population calculator (`neq`, "
                "`hellinger`, ...) to `variable`, or compares `variable` itself"
            )
        if "dist_label" in calculator.model_fields_set:
            raise ValueError(
                f"the filter calculator sets dist_label {calculator.dist_label!r}: "
                "the filter names its input in `variable` alone"
            )
        return self

    @property
    def labelled_calculator(self) -> CalculatorConfig | None:
        """The calculator applied to ``variable``, labelled as a composite labels one."""
        if self.calculator is None:
            return None
        return self.calculator.model_copy(update={"dist_label": self.variable})

    @property
    def input_dists(self) -> list[DistRef]:
        """The labelled calculator, else ``variable``: the recipe keeps population labels."""
        labelled = self.labelled_calculator
        return [self.variable] if labelled is None else [labelled]
