# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The variables of one run: the catalog that every carrier validates against.

``Variables`` holds the catalog while it grows. Each model declares the variables that
it introduces when it is constructed (``declare``). The host closes the catalog
(``seal``) once they all have. The units of those variables are those of
``neurde.units.table.Units``. ``seal`` checks that the two agree. The file is separate
from ``catalog`` because ``neurde.context`` and the physics parameters import the growing
table, and the carrier imports only the sealed one.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from neurde.fields.variables.catalog import VariableCatalog, build_variable_catalog
from neurde.fields.variables.core import core_variables
from neurde.units.table import MissingUnitDeclarationError, Units

if TYPE_CHECKING:
    from neurde.fields.variables.spec import VariableSpec


class Variables:
    """
    The variables of one run: open while the models declare, then sealed.

    The object is created holding only the core variables. With the units of the run, it
    is the part of the context that is written after the context is built.

    Attributes:
        sealed: Whether the host has closed the catalog. Nothing is added after that.
    """

    def __init__(self) -> None:
        self._catalog: VariableCatalog = build_variable_catalog()
        self.sealed = False
        self.declare(core_variables())

    @property
    def catalog(self) -> VariableCatalog:
        """
        Every variable of the run, readable once sealed.

        Before the seal the catalog is partial, because a model not yet built has not
        declared. A copy taken then would miss what came after.

        Raises:
            RuntimeError: If the catalog is not sealed.
        """
        if not self.sealed:
            raise RuntimeError(
                "the variables are not sealed: the variables of the run are known "
                "once every model has declared and the host has closed them"
            )
        return self._catalog

    def declare(self, variables: Iterable[VariableSpec]) -> None:
        """
        Add the variables that one model introduces.

        Once sealed, a declaration that the catalog already holds is still accepted. A
        new one is refused, and the error names what it would have added.

        Args:
            variables: The variables that the model declares.

        Raises:
            RuntimeError: If the catalog is sealed and a variable is new.
        """
        catalog = build_variable_catalog(self._catalog.specs.values(), variables)
        if self.sealed:
            added = sorted(
                name for _, name in catalog.specs.keys() - self._catalog.specs
            )
            if added:
                raise RuntimeError(
                    "the variables are sealed: every model declares when it is built, "
                    f"before the host closes them; this would add {added}"
                )
            return
        self._catalog = catalog

    def seal(self, units: Units) -> None:
        """
        Close the catalog once every model has declared, and check it against the units.

        Every variable that is marked for conversion must have an entry with a factor.
        Every recorded variable must have an entry. The entry is ``-`` for a pure
        number, because the writer puts a unit on every dataset that it records.
        Otherwise the run is misconfigured. The host calls this after its models are
        built.

        Args:
            units: The unit table of the run.

        Raises:
            MissingUnitDeclarationError: If a converted variable has no entry with a
                factor, or a recorded variable has no entry.
        """
        for spec in self._catalog.convertible():
            entry = units.get(spec.name)
            if entry is None or entry.factor is None:
                raise MissingUnitDeclarationError(spec.name, spec.owner)
        for spec in self._catalog.specs.values():
            if spec.record and units.get(spec.name) is None:
                raise MissingUnitDeclarationError(spec.name, spec.owner, recorded=True)
        self.sealed = True
