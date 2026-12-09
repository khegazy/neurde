# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The units of one run: its system, its conversion and the unit of each quantity.

``Units`` is separate from ``system.py`` and ``conversion.py`` because those two are
frozen records. The entries of ``Units`` are the one part of the units of a run that is
written after the context is built.

``Units`` owns the three. ``system`` (``neurde.units.system.UnitSystem``) is the record
that the ``units:`` block of the case resolves to. ``conversion``
(``neurde.units.conversion.ConversionFactors``) says how a quantity converts to lattice
units. The entries hold one quantity each: its dimension, unit label, conversion factor
and offset. The entries grow as each model declares the dimensions of what it introduces
(``declare``) until the host closes them (``seal``).

The class renders the label and the factor of a quantity from its one dimension when it
makes the entry, so the two cannot disagree. A unit belongs to the quantity and not to
the model that first mentioned it.
"""

from __future__ import annotations

import math
from collections.abc import ItemsView, Mapping
from dataclasses import dataclass, replace
from typing import Any

from neurde.constants import UNITS_PIPELINE_INVARIANT_RTOL, UNITS_SIGNATURE_COMPARE_ATOL
from neurde.units.conversion import ConversionFactors
from neurde.units.dimension import UnitDimension
from neurde.units.labels import DIMENSIONLESS_LABEL
from neurde.units.quantities import (
    CORE_QUANTITIES,
    REDUCTIONS,
    quantity_factor,
    quantity_label,
)
from neurde.units.system import UnitSystem
from neurde.utils.dict_utils import NOTHING


@dataclass(frozen=True, slots=True)
class UnitEntry:
    """
    One quantity's units: what it is, how it is written and how it converts.

    Args:
        dimension: The dimension of the quantity. None for a pure number.
        label: The label, rendered from ``dimension`` or taken from the label that a
            reloaded file has for this name.
        factor: The conversion factor, rendered from ``dimension``. None for a pure
            number, which does not convert.
        offset: The reference level that the lattice value is measured from:
            ``(v - offset) / factor``. Default 0.
    """

    dimension: UnitDimension | None
    label: str
    factor: float | None
    offset: float = 0.0


class MissingUnitDeclarationError(ValueError):
    """
    A variable that must be converted or recorded lacks its unit entry.

    Args:
        name: Name of the variable.
        owner: The contributor that must declare the unit. An empty string reads as "its
            owner" in the message.
        recorded: True when the run records the variable. False when the variable is
            marked for unit conversion.
    """

    def __init__(self, name: str, owner: str, *, recorded: bool = False) -> None:
        who = owner or "its owner"
        super().__init__(
            f"variable {name!r} is recorded but {who} declares no unit for it "
            "(a pure number is declared with dimension None)"
            if recorded
            else f"variable {name!r} is marked for unit conversion but {who} "
            "declares no dimension for it"
        )


class UnitDeclarationConflictError(ValueError):
    """
    Two contributors gave the same quantity different units.

    Args:
        name: Name of the quantity.
        first: The first declaration.
        second: The conflicting declaration.
    """

    def __init__(self, name: str, first: object, second: object) -> None:
        super().__init__(
            f"quantity {name!r} is declared as {first!r} and as {second!r}"
        )


class Units:
    """
    The units of one run: system, conversion and the unit of each quantity.

    The entries are open while models declare and sealed afterwards. A new object holds
    only the core quantities. Each model declares what it introduces from its own
    constructor (``declare``, ``share_entries`` and ``set_offsets``). The host closes
    the entries (``seal``) once they all have. They are the one part of the units of a
    run that is written after the context is built.

    Args:
        system: The unit system of the case.
        conversion: The conversion factors between the physical frame and the lattice
            frame.
        stored_labels: The label table of a reloaded dataset. A stored label replaces
            the rendered one on the entry it names. Default empty.

    Attributes:
        system: The unit system of the case.
        conversion: The conversion factors of the run.
        sealed: True once the host closes the entries after every model has declared.
            Nothing is added after.
    """

    def __init__(
        self,
        system: UnitSystem,
        conversion: ConversionFactors,
        *,
        stored_labels: Mapping[str, str] = NOTHING,
    ) -> None:
        self.system = system
        self.conversion = conversion
        self._stored_labels: Mapping[str, str] = dict(stored_labels)
        self._entries: dict[str, UnitEntry] = {}
        self.sealed = False
        self.declare(CORE_QUANTITIES)

    def __getitem__(self, name: str) -> UnitEntry:
        """The entry of a name, or a ``KeyError`` that names the rule."""
        entry = self.get(name)
        if entry is None:
            raise KeyError(
                f"{name!r} is not in the units. The contributor that introduces "
                "it declares its dimension (None for a pure number) in `unit_dimensions`."
            )
        return entry

    def get(self, name: str) -> UnitEntry | None:
        """
        Return the entry of a name, or None when nothing declared it.

        A reduction of a declared quantity, ``<name>_<reduction>`` for one of
        :data:`~neurde.units.quantities.REDUCTIONS`, has the entry of the quantity it
        reduces and no offset. A name that a model declared keeps its own entry.

        Args:
            name: Name of the quantity.

        Returns:
            The entry, or None.
        """
        entry = self._entries.get(name)
        if entry is None:
            field, _, reduction = name.rpartition("_")
            reduced = self._entries.get(field)
            if reduction in REDUCTIONS and reduced is not None:
                return replace(reduced, offset=0.0)
        return entry

    def items(self) -> ItemsView[str, UnitEntry]:
        """
        Return a view of every quantity and its entry.

        Returns:
            The view over name and entry pairs.
        """
        return self._entries.items()

    def declare(self, unit_dimensions: Mapping[str, UnitDimension | None]) -> None:
        """
        Add the dimension of each quantity a model introduces.

        The method renders the label and the factor of an entry from its one dimension,
        so the two cannot disagree. A model with no unit system has no symbols to name a
        unit with, so its quantities get the label ``"-"``. A name that is already
        present with a different entry raises ``UnitDeclarationConflictError``. The same
        entry twice is accepted, and a redeclaration keeps the offset that the entry
        already has. Once the units are sealed, a new name raises ``RuntimeError``.

        Args:
            unit_dimensions: The dimension of each new quantity by name. None is a pure
                number.
        """
        made: dict[str, UnitEntry] = {}
        for name, dimension in unit_dimensions.items():
            if dimension is None:
                label, factor = DIMENSIONLESS_LABEL, None
            else:
                # A model with no unit system has no symbols to name a unit with: its
                # quantities carry no unit in any frame, which `"-"` says.
                label = (
                    DIMENSIONLESS_LABEL
                    if self.system.name is None
                    else quantity_label(
                        name, dimension, self.system.symbols, self.conversion.dim
                    )
                )
                factor = quantity_factor(
                    dimension, self.conversion, self.conversion.dim
                )
            made[name] = UnitEntry(
                dimension, self._stored_labels.get(name, label), factor
            )
        self._commit(self._merged(made))

    def share_entries(self, entries: Mapping[str, UnitEntry]) -> None:
        """
        Give each name a copy of an entry already held.

        A population takes the entry of its moment. The copies carry no offset, because
        the reference level belongs to the moment and not to what reconstructs it.

        Args:
            entries: The entries to copy, by the new name.
        """
        made = {name: replace(entry, offset=0.0) for name, entry in entries.items()}
        self._commit(self._merged(made))

    def set_offsets(self, offsets: Mapping[str, float]) -> None:
        """
        Set the reference level of quantities already held.

        The offset is the value that the lattice number is measured from:
        ``(v - offset) / factor``. To set a level different from one already set is a
        conflict.

        Args:
            offsets: The reference level of each quantity, by name.

        Raises:
            KeyError: If a name is not in the units.
            UnitDeclarationConflictError: If a name already has a different level.
        """
        merged = dict(self._entries)
        for name, offset in offsets.items():
            prior = merged.get(name)
            if prior is None:
                raise KeyError(
                    f"an offset is declared for {name!r}, which is not in the units; "
                    "declare its dimension first"
                )
            if prior.offset not in (0.0, offset):
                raise UnitDeclarationConflictError(
                    f"{name} (offset)", prior.offset, offset
                )
            merged[name] = replace(prior, offset=offset)
        self._commit(merged)

    def _merged(self, made: Mapping[str, UnitEntry]) -> dict[str, UnitEntry]:
        """The entries with *made* added, a different entry for a name conflicting."""
        merged = dict(self._entries)
        for name, entry in made.items():
            prior = merged.get(name)
            if prior is None:
                merged[name] = entry
            elif replace(entry, offset=prior.offset) != prior:
                raise UnitDeclarationConflictError(name, prior, entry)
        return merged

    def _commit(self, entries: dict[str, UnitEntry]) -> None:
        """
        Take *entries* as the entries of the units.

        Once sealed, a declaration already held is accepted. A new one is refused, and
        the error names what it would have added.

        Args:
            entries: The merged entries.

        Raises:
            RuntimeError: If the units are sealed and *entries* adds or changes a name.
        """
        if self.sealed:
            added = sorted(
                name for name in entries if entries[name] != self._entries.get(name)
            )
            if added:
                raise RuntimeError(
                    "the units are sealed: every model declares when it is built, "
                    f"before the host closes them; this would add {added}"
                )
            return
        self._entries = entries

    def seal(self) -> None:
        """Close the entries once every model has declared."""
        self.sealed = True

    def record(self) -> dict[str, Any]:
        """
        Return the part of the units that a simulation checkpoint stores.

        A checkpoint holds the state in the lattice frame, and a resume skips input
        normalization. The characteristic scales, the spatial dimension and the offsets of
        the entries must therefore match on resume, or the rollout continues in another
        gauge and records wrong physical observables. :meth:`matches` checks them.

        Returns:
            The ``characteristic_scales`` by name, the ``scale_factor_dim`` and the
            non-zero ``reference_offsets`` by quantity. A mapping is ``None`` when it is
            empty.
        """
        scales = self.conversion.characteristic_scales
        offsets = {name: entry.offset for name, entry in self.items() if entry.offset}
        return {
            "characteristic_scales": scales or None,
            "scale_factor_dim": self.conversion.dim,
            "reference_offsets": offsets or None,
        }

    def matches(self, saved: Mapping[str, Any]) -> bool:
        """
        Tell whether these units agree with a record that a checkpoint stored.

        The scales and the offsets agree when they name the same quantities and each pair
        is within ``UNITS_PIPELINE_INVARIANT_RTOL``. A record without
        ``reference_offsets`` agrees with units that have none.

        Args:
            saved: The record of :meth:`record`, as a checkpoint stored it.

        Returns:
            ``True`` if the record agrees.
        """
        if saved.get("scale_factor_dim") != self.conversion.dim:
            return False
        current = self.record()
        for key in ("characteristic_scales", "reference_offsets"):
            before, now = saved.get(key), current[key]
            if (before is None) != (now is None):
                return False
            if before is not None and now is not None:
                if set(before) != set(now):
                    return False
                if not all(
                    math.isclose(
                        before[name],
                        now[name],
                        rel_tol=UNITS_PIPELINE_INVARIANT_RTOL,
                        abs_tol=UNITS_SIGNATURE_COMPARE_ATOL,
                    )
                    for name in before
                ):
                    return False
        return True
