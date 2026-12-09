# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The variables of one run, sealed when the context is built.

``VariableCatalog`` is the table that the carrier validates each assign against. The
table is keyed by partition and name. It is separate from ``spec``, which defines one
variable, and from ``registry``, which collects the table while a run is built. The
carrier, the data sample and the scoped tables import the sealed table without the
registry.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass

from neurde.fields.constants import CatalogPartition
from neurde.fields.variables.spec import VariableSpec

CatalogKey = tuple[CatalogPartition, str]


class VariableConflictError(ValueError):
    """
    The error for two declarations of one variable that differ.

    Args:
        key: The partition and the name of the variable.
        first: The owner of the first declaration.
        second: The owner of the second declaration.
    """

    def __init__(self, key: CatalogKey, first: str, second: str) -> None:
        partition, name = key
        super().__init__(
            f"variable {name!r} of partition {partition!r} is declared differently "
            f"by {first!r} and {second!r}"
        )


@dataclass(frozen=True, slots=True)
class VariableCatalog:
    """
    Every variable of a run, by partition and name.

    The table is keyed by both, because a declaration claims a name within one
    partition. The recorded and converted flags are facts about a variable in its
    partition. A table keyed by name would let one partition's flags answer for
    another's.

    Args:
        specs: The declaration of each variable, by partition and name.
    """

    specs: Mapping[CatalogKey, VariableSpec]

    def get(self, name: str, partition: CatalogPartition) -> VariableSpec | None:
        """
        Return the spec of a name in a partition.

        The carrier asks this before an assign. An undeclared name is an error that the
        caller reports with its own message.

        Args:
            name: The name of the variable.
            partition: The partition to look in.

        Returns:
            The spec, or ``None`` when the name is not declared in *partition*.
        """
        return self.specs.get((partition, name))

    def partitions_of(self, name: str) -> tuple[CatalogPartition, ...]:
        """
        Return the partitions that declare a name.

        Args:
            name: The name of the variable.

        Returns:
            The partitions, in the order of the table. Empty when no partition declares
            *name*.
        """
        return tuple(p for p, n in self.specs if n == name)

    def with_variables(self, *specs: VariableSpec) -> VariableCatalog:
        """
        Return this table plus some specs, as a new table.

        The seal is immutable. A scope that knows more than the contributors of the run
        gets a widened copy and does not change what the run was built with. A
        dataloader that is asked for every observable in a file is such a scope. A name
        that the table has is declared again alike or not at all, as in
        :func:`build_variable_catalog`.

        Args:
            *specs: The variables to add.

        Returns:
            The widened table.
        """
        return build_variable_catalog(self.specs.values(), specs)

    def refuse_unmet_reads(self, readers: Mapping[str, Collection[str]]) -> None:
        """
        Refuse a run in which a component reads a variable that nothing declares.

        The class that writes a variable declares it. So an unmet read is a component
        whose writer is not part of the run. A closure that needs a magnetic field on a
        physics that has none is an example. A stabilizer that reads the scratch of
        another collision is another. Without this check the run would fail with a bare
        ``KeyError`` on the first step. One message lists every component with a missing
        name.

        Args:
            readers: The variables that each component reads, by the name of the
                component as the message shows it.

        Raises:
            ValueError: If a component reads a name that the table does not declare.
        """
        declared = set(self.names())
        unmet = {
            who: sorted(set(names) - declared)
            for who, names in readers.items()
            if set(names) - declared
        }
        if unmet:
            listed = "; ".join(f"{who} reads {names}" for who, names in unmet.items())
            raise ValueError(
                f"{listed}. No component of this run declares them: a variable is "
                "declared by the class that writes it, so use a physics, collision or "
                "stabilizer that does, or drop the component that reads it."
            )

    def names(self) -> tuple[str, ...]:
        """
        Return every declared name, once.

        Returns:
            The names, sorted, whatever partition declared them.
        """
        return tuple(sorted({name for _, name in self.specs}))

    def partition_names(self, partition: CatalogPartition) -> tuple[str, ...]:
        """
        Return the names that a partition declares.

        Args:
            partition: The partition to list.

        Returns:
            The names, sorted.
        """
        return tuple(sorted(n for p, n in self.specs if p == partition))

    def recorded(
        self, partition: CatalogPartition | None = None, *, forecast: bool = False
    ) -> tuple[str, ...]:
        """
        Return the names that a rollout records.

        Args:
            partition: The partition to list. ``None`` lists every partition.
            forecast: Whether the rollout keeps its forecast in memory and not in a file.
                The forecast records the names that only it records as well.

        Returns:
            The names, sorted, one for each recorded spec.
        """
        return tuple(
            sorted(
                name
                for (p, name), spec in self.specs.items()
                if (spec.record or (forecast and spec.forecast))
                and (partition is None or p == partition)
            )
        )

    def convertible(self) -> tuple[VariableSpec, ...]:
        """
        Return the variables that ``units_norm`` must have a label and a factor for.

        Returns:
            The specs with the frame policy ``convert``, in the order of the table.
        """
        return tuple(
            spec
            for _, spec in sorted(self.specs.items())
            if spec.frame_policy == "convert"
        )


def build_variable_catalog(*groups: Iterable[VariableSpec]) -> VariableCatalog:
    """
    Merge the declarations of the contributors into one table.

    A variable that two contributors declare for the same partition must be declared
    identically. A last-writer-wins rule would let a component quietly redefine the
    variable of a physics. The same name in two partitions is not a conflict. See
    :class:`VariableCatalog`.

    Args:
        *groups: The declarations of each contributor.

    Returns:
        The merged table.

    Raises:
        VariableConflictError: If two declarations of one variable differ.
    """
    table: dict[CatalogKey, VariableSpec] = {}
    for group in groups:
        for spec in group:
            key: CatalogKey = (spec.partition, spec.name)
            prior = table.get(key)
            if prior is not None and prior != spec:
                raise VariableConflictError(key, prior.owner, spec.owner)
            table[key] = spec
    return VariableCatalog(dict(sorted(table.items())))
