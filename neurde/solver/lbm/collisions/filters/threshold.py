# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold Threshold, the filter that selects the cells where a variable reaches a cutoff.

The filter registers as ``threshold``. Its config is
:class:`~neurde.config.collisions.filters.threshold.ThresholdFilterConfig`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torch import Tensor

from neurde.calculators import BaseCalculator, build_calculator
from neurde.calculators.base import Kind
from neurde.config.collisions.filters.threshold import ThresholdFilterConfig
from neurde.solver.lbm.collisions.filters.base_filter import BaseFilter
from neurde.solver.lbm.collisions.filters.filter_registry import register_filter

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.solver.lbm.collisions.common.base_collision import BaseCollision

PARTITIONS = ("dists", "observables", "mesoscopic")
"""The partitions a compared variable is looked up in, in this order."""


@register_filter("threshold")
class Threshold(BaseFilter[ThresholdFilterConfig]):
    """
    Select the cells where ``variable``, or a calculator of it, reaches ``cutoff``.

    Without a calculator the filter compares the variable itself, which must have one
    value per cell. With one, it compares the calculator's one output, which must be a
    scalar. The calculator takes the collision as its host. The comparison is elementwise,
    so it compiles into the step.

    Args:
        config: The filter's block.
        collision: The collision the filter serves.

    Raises:
        ValueError: If the calculator does not emit exactly one scalar, if ``variable`` is
            in none of the partitions or has more than one value per cell, or if the
            filter reads what the collision writes.
    """

    calculator: BaseCalculator[Any] | None
    """The calculator applied to ``variable``, or ``None`` to compare it as it is."""
    partition: str
    """The partition that holds what is read: that of ``variable`` without a calculator."""

    def __init__(
        self, config: ThresholdFilterConfig, *, collision: BaseCollision[Any]
    ) -> None:
        super().__init__(config, collision=collision)
        labelled = config.labelled_calculator
        if labelled is None:
            self.calculator = None
            self.partition = self.partition_of(config.variable, collision)
            read = {(self.partition, config.variable)}
        else:
            self.calculator = build_calculator(labelled)
            outputs = self.calculator.outputs()
            if len(outputs) != 1 or outputs[0].kind != Kind.SCALAR:
                raise ValueError(
                    "a threshold filter compares one scalar per cell, but the "
                    f"calculator {labelled.type!r} emits "
                    f"{[(output.label, str(output.kind)) for output in outputs]}"
                )
            self.partition = "dists"
            read = {(partition, name) for partition, name in self.calculator.requires()}
        self.refuse_collision_outputs((name for _, name in read), collision)
        # Populations are the population model's business, not a component's reads.
        self.reads = frozenset(name for partition, name in read if partition != "dists")

    @staticmethod
    def partition_of(variable: str, collision: BaseCollision[Any]) -> str:
        """
        Find the partition of a variable compared with no calculator.

        The collision's own catalog is too narrow: a numeric collision's holds no
        observable, although every carrier in a run has them. So the variable is looked
        up among the populations and observables of the physics too.

        Args:
            variable: The name in the filter's config.
            collision: The collision the filter serves.

        Returns:
            ``"observables"`` or ``"mesoscopic"``.

        Raises:
            ValueError: If the variable is a population, which has one value per
                velocity, a field of more than one component, or in no partition.
        """
        context = collision.context
        physics = {
            (spec.partition, spec.name): spec
            for spec in context.physics_cls.variables(context.grid.D)
        }
        populations = context.physics_cls.populations
        if variable in (*populations.labels, *populations.equilibria):
            raise ValueError(
                f"the threshold filter compares {variable!r} with no calculator, but a "
                "population has one value per velocity: set `calculator`, such as "
                "`{type: neq, variations: [L2]}`"
            )
        for partition in PARTITIONS:
            spec = physics.get((partition, variable)) or collision.field_catalog.get(
                variable, partition
            )
            if spec is None:
                continue
            if partition == "dists" or spec.components != 1:
                raise ValueError(
                    f"the threshold filter compares {variable!r} with no calculator, "
                    "but it has more than one value per cell: compare a scalar, or set "
                    "a `calculator` of one scalar output"
                )
            return partition
        raise ValueError(
            f"the threshold filter compares {variable!r}, which is no population, "
            f"observable or mesoscopic variable of the {type(collision).__name__} "
            f"collision or of the {context.physics_cls.__name__} physics"
        )

    def mask(self, fields: Fields, collision: BaseCollision[Any]) -> Tensor:
        """
        Return the cells where the score is at least ``cutoff``.

        Args:
            fields: The carrier, in the solver's units.
            collision: The collision the filter serves, the host of the calculator.

        Returns:
            A boolean tensor that broadcasts to ``(batch, 1, *grid)``.
        """
        if self.calculator is None:
            score = getattr(fields, self.partition)[self.config.variable]
        else:
            (score,) = self.calculator.compute(fields, collision).values()
        return (score >= self.config.cutoff).to(device=collision.numeric.device)
