# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Run the configured set of calculators of a case, a learned model or a physics.

``Calculator`` builds the calculators of a config list, rejects duplicate output labels
and computes all outputs. The file is separate from ``base.py`` and ``registry.py``
because it imports both, with the field and unit tables and the plugin loader. Neither
of them can import it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING, Any

import torch

from neurde.calculators.base import (
    BaseCalculator,
    CalculatorContext,
    ChannelDims,
    Output,
)
from neurde.calculators.registry import (
    CALCULATOR_REGISTRY,
    build_calculator,
    default_config,
)
from neurde.config.components.calculators import (
    AnyCalculatorConfig,
    PopulationConfig,
)
from neurde.config.plugins import load_external_plugins
from neurde.fields import Fields
from neurde.fields.constants import VECTOR_OBSERVABLES, FieldPartition
from neurde.fields.variables.spec import VariableSpec, observable

if TYPE_CHECKING:
    from neurde.physics_schemes.base.physics import BasePhysics
    from neurde.units.dimension import UnitDimension
    from neurde.units.table import Units

type Tensor = torch.Tensor


def compute_checked(
    calc: BaseCalculator[Any], fields: Fields, solver: CalculatorContext
) -> dict[str, Tensor]:
    """
    Compute the outputs of a calculator and name what it reads that the fields lack.

    Args:
        calc: The calculator.
        fields: The live fields of the run.
        solver: The calculator host.

    Returns:
        The outputs of ``calc`` by label.

    Raises:
        KeyError: If ``calc`` reads a field that the fields do not hold. The message
            names the missing fields.
    """
    absent = [
        f"{partition}.{name}"
        for partition, name in calc.requires()
        if name not in getattr(fields, partition)
    ]
    if absent:
        raise KeyError(
            f"calculator {calc.label!r} reads {absent}, which the fields do not hold "
            "(name it in the loader's input populations)"
        )
    return calc.compute(fields, solver)


def populations_read(entries: Sequence[str | AnyCalculatorConfig]) -> set[str]:
    """
    List the populations that an ``input_dists`` list reads from the fields.

    A name that is no calculator is a stored population. A calculator reads the
    populations it requires. For example, ``neq`` of ``F`` reads ``F`` and ``Feq``.

    Args:
        entries: The ``input_dists`` entries. Each is a name or a calculator config.

    Returns:
        The names of the populations that the entries read.
    """
    load_external_plugins()
    reads: set[str] = set()
    for entry in entries:
        if isinstance(entry, str) and entry not in CALCULATOR_REGISTRY:
            reads.add(entry)
            continue
        config = default_config(entry) if isinstance(entry, str) else entry
        reads.update(
            name
            for partition, name in build_calculator(config).requires()
            if partition == "dists"
        )
    return reads


def _has_dimension(units: Units, name: str) -> bool:
    entry = units.get(name)
    return entry is not None and entry.dimension is not None


class Calculator:
    """
    The composite runner of the calculators that a list of entries configures.

    The runner reads the partitions of the live :class:`~neurde.fields.Fields`. Use
    :meth:`apply` when the derived outputs must refresh at every step, such as
    vorticity. Use :meth:`apply_missing` or :meth:`compute_missing` only to fill the
    keys that are absent and leave the present ones alone. Feature assembly and the
    optional equilibrium extras do so.

    Args:
        config: What a case asked for. A configured calculator
            (:data:`~neurde.config.components.calculators.AnyCalculatorConfig`) is built.
            A bare string is a calculator with its defaults when one carries that tag.
            Any other string is a stored population or observable, which needs no
            calculator. :attr:`feature_labels` names it.
        dist_label: The population that every calculator of a population reads, in place
            of the one in its config. ``None`` keeps the config's.
        featurize: Whether the outputs take the layout of a learned input.

    Attributes:
        calculators: The built calculators, in the order of ``config``.
        feature_labels: The labels of every entry in the order listed. An entry is the
            outputs of a calculator or the name of a stored field.

    Raises:
        ValueError: If the calculators emit one label more than once.
    """

    featurize: bool
    calculators: list[BaseCalculator[Any]]
    feature_labels: list[str]

    def __init__(
        self,
        config: Sequence[str | AnyCalculatorConfig],
        dist_label: str | None = None,
        featurize: bool = False,
    ) -> None:
        load_external_plugins()
        self.featurize = featurize
        self.calculators = []
        self.feature_labels = []
        for entry in config:
            if isinstance(entry, str):
                if entry not in CALCULATOR_REGISTRY:
                    self.feature_labels.append(entry)
                    continue
                entry = default_config(entry)
            if dist_label is not None and isinstance(entry, PopulationConfig):
                entry = entry.model_copy(update={"dist_label": dist_label})
            calculator = build_calculator(entry, featurize=featurize)
            self.calculators.append(calculator)
            self.feature_labels.extend(calculator.labels())
        emitted = Counter(self.labels())
        repeated = sorted(label for label, n in emitted.items() if n > 1)
        if repeated:
            raise ValueError(
                f"the calculators emit {repeated} more than once: a later output would "
                "overwrite an earlier one, and a model would read the feature twice"
            )

    @property
    def pointwise(self) -> bool:
        """Whether the output of a cell depends on the inputs of that cell alone."""
        return all(calc.pointwise for calc in self.calculators)

    def require_physics(self, physics: BasePhysics[Any]) -> None:
        """
        Refuse a physics that one of the calculators has no meaning for.

        Args:
            physics: The physics of the run.
        """
        for calc in self.calculators:
            calc.require_physics(physics)

    def variables(self, D: int, units: Units) -> tuple[VariableSpec, ...]:
        """
        Declare the variables that the calculators write.

        They are the variables of a case's ``output_variables``. A returned variable is
        declared like any other, which lets the sealed table be the whole set. The
        table must hold a unit for every one, or the run is refused when it seals the
        table. The table holds the core quantities, such as ``vorticity``, and the
        quantities of the physics, such as the ``current`` of MHD and the ``Fneq`` of
        a population. A calculator that writes any other label declares its unit with
        :meth:`BaseCalculator.unit_dimensions`, and the caller declares :meth:`unit_dimensions`
        along with the variables. The frame policy of a variable is ``convert`` when the
        calculator or the units of the run give its name a dimension. It is
        ``passthrough`` when the name is a pure number, as for ``hellinger``.

        Args:
            D: The number of spatial dimensions.
            units: The unit table of the run, after its physics declared its quantities.

        Returns:
            One variable spec for each label of the calculators.
        """
        declared = self.unit_dimensions()
        dimensioned = {
            name: declared[name] is not None
            if name in declared
            else _has_dimension(units, name)
            for name in self.labels()
        }
        return tuple(
            observable(
                name,
                D,
                owner="case.output_variables",
                vector=name in VECTOR_OBSERVABLES,
                frame_policy="convert" if has_dimension else "passthrough",
            )
            for name, has_dimension in dimensioned.items()
        )

    def unit_dimensions(self) -> dict[str, UnitDimension | None]:
        """
        Collect the units that the calculators declare for their outputs.

        Returns:
            The dimension of each declared output by label, from
            :meth:`BaseCalculator.unit_dimensions`.

        Raises:
            ValueError: If a calculator declares a unit for a label that it does not
                emit.
        """
        declared: dict[str, UnitDimension | None] = {}
        for calc in self.calculators:
            own = calc.unit_dimensions()
            stray = sorted(set(own) - set(calc.labels()))
            if stray:
                raise ValueError(
                    f"{type(calc).__name__} declares units for {stray}, which it does "
                    f"not emit (it emits {calc.labels()})"
                )
            declared.update(own)
        return declared

    def outputs(self) -> list[Output]:
        """
        List the outputs of every calculator.

        Returns:
            The outputs, in the order of the calculators.
        """
        return [output for calc in self.calculators for output in calc.outputs()]

    def labels(self) -> list[str]:
        """
        List the labels of every output.

        Returns:
            The labels, in the order of :meth:`outputs`.
        """
        return [output.label for output in self.outputs()]

    def channels(self, label: str, dims: ChannelDims) -> int | None:
        """
        Count the channels per cell of the output with a label.

        Args:
            label: The label of the output.
            dims: The dimension and the population count of the run.

        Returns:
            The channel count, or ``None`` when no calculator emits ``label``.
        """
        for output in self.outputs():
            if output.label == label:
                return output.channels(dims, featurized=self.featurize)
        return None

    def compute(self, fields: Fields, solver: CalculatorContext) -> dict[str, Tensor]:
        """
        Compute every output from the live fields without writing to them.

        Args:
            fields: The live fields of the run.
            solver: The calculator host.

        Returns:
            The outputs by label.
        """
        results: dict[str, Tensor] = {}
        for calc in self.calculators:
            results.update(compute_checked(calc, fields, solver))
        return results

    def labels_needing_grid(self, stored: Collection[str]) -> list[str]:
        """
        List the outputs that a host with no grid cannot compute.

        Args:
            stored: The names of the fields that the partition stores.

        Returns:
            The labels of the calculators that differentiate and whose field the
            partition does not store.
        """
        return [
            label
            for calc in self.calculators
            if calc.needs_grid(stored)
            for label in calc.labels()
        ]

    def compute_missing(
        self,
        fields: Fields,
        solver: CalculatorContext,
        *,
        partition: FieldPartition,
    ) -> dict[str, Tensor]:
        """
        Compute every output and reuse a base field that the partition stores.

        The method takes the base field of a calculator from ``fields.<partition>``
        where it is stored and applies the reductions and the layout to it. It computes
        the field otherwise. It does not mutate ``fields``. See :meth:`apply_missing`.

        Args:
            fields: The live fields of the run.
            solver: The calculator host.
            partition: The partition that may hold the stored base fields.

        Returns:
            The outputs by label.
        """
        stored = getattr(fields, partition)
        results: dict[str, Tensor] = {}
        for calc in self.calculators:
            derived = calc.from_stored(stored)
            if derived is None:
                derived = compute_checked(calc, fields, solver)
            results.update(derived)
        return results

    def apply(
        self,
        fields: Fields,
        solver: CalculatorContext,
        *,
        partition: FieldPartition,
    ) -> Fields:
        """
        Recompute every output and write it to ``fields.<partition>``.

        Args:
            fields: The live fields of the run. The method writes to it in place.
            solver: The calculator host.
            partition: The partition that receives the outputs.

        Returns:
            ``fields``.
        """
        bag = getattr(fields, partition)
        for key, value in self.compute(fields, solver).items():
            bag[key] = value
        return fields

    def apply_missing(
        self,
        fields: Fields,
        solver: CalculatorContext,
        *,
        partition: FieldPartition,
    ) -> Fields:
        """
        Write the results of :meth:`compute_missing` to ``fields.<partition>``.

        Args:
            fields: The live fields of the run. The method writes to it in place.
            solver: The calculator host.
            partition: The partition that holds the stored base fields and receives the
                outputs.

        Returns:
            ``fields``.
        """
        bag = getattr(fields, partition)
        for key, value in self.compute_missing(
            fields, solver, partition=partition
        ).items():
            bag[key] = value
        return fields
