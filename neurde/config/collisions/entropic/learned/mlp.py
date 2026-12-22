# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define EntropicMLPCollision, the config of the method ``mlp``.

It registers with ``COLLISION_CONFIGS`` as ``("entropic", "mlp")``. Each ``(type, method)`` has its
own module, so that the config tree mirrors the solver's ``collisions/`` tree.
"""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, model_validator

from neurde.config.collisions.common.base_collision import COLLISION_CONFIGS
from neurde.config.collisions.entropic.entropic import (
    EntropicBGKCollision,
    LearnedStabilizerConfig,
)
from neurde.config.components.calculators import AnyCalculatorConfig


class FilterConfig(BaseModel):
    """
    The filter that restricts the cells where a stabilizer acts.

    The model acts where the calculator ``function`` evaluates to at least ``cutoff``.
    The calculator must emit a single field.
    """

    model_config = ConfigDict(extra="forbid")

    # The calculator that scores each cell. It emits one field, which ``cutoff`` bounds.
    function: AnyCalculatorConfig
    # The score at or above which the model acts. It has the unit of the output of
    # ``function``.
    cutoff: float

    @model_validator(mode="after")
    def _function_needs_no_grid(self) -> FilterConfig:
        """
        Refuse a calculator that differentiates over a grid.

        The filter runs inside the stabilizer, which has no grid. A curl, a
        divergence or a gradient raises at the first step, so the config refuses it.

        Returns:
            The config itself.

        Raises:
            ValueError: If the calculator takes a spatial derivative.
        """
        if self.function.differentiates:
            raise ValueError(
                f"the filter calculator {self.function.type!r} takes a spatial "
                "derivative, and a stabilizer has no grid to take it over: use a "
                "calculator of the populations or the observables, such as `neq`, "
                "`hellinger` or `mach`"
            )
        return self


@COLLISION_CONFIGS.register
class EntropicMLPCollision(LearnedStabilizerConfig, EntropicBGKCollision):
    """The MLP-based adaptive stabilizer scaling."""

    # Where the network runs does not change the function of the parameters it holds.
    INTERFACE_EXEMPT: ClassVar[frozenset[str]] = (
        LearnedStabilizerConfig.INTERFACE_EXEMPT | {"filter_config"}
    )

    # The method that selects this class in ``COLLISION_CONFIGS``, with its type.
    method: Literal["mlp"] = "mlp"
    # The widths of the dense layers, input first and output last. A ``-1`` stands for
    # the number of feature channels.
    layer_widths: list[int]
    # The activation between layers: ``tanh``, ``relu``, ``gelu`` or ``selu``, in any
    # case.
    activation: str = "relu"
    # The activation after the last layer, from the same names. ``None`` adds none.
    output_activation: str | None = None
    # The cells where the network runs. The other cells keep ``alpha_init``. ``None``
    # means every cell.
    filter_config: FilterConfig | None = None
