# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The variable tables for scopes that are not a whole run.

A rollout reads the table that ``build_context`` sealed. That is the main case: every
name that a run can write is fixed before the first step. Two scopes are narrower than a
run and cannot use that table.

A **component trained on its own** has no run to seal its table. A learned closure equilibrium, a
stabilizer and a surrogate are such components. The component is built from a
checkpoint and a label list. It declares a table of exactly the names that it can touch.
This keeps the guarantee that a component cannot write outside its own vocabulary.

A **dataloader** can be asked for every observable in a file
(``input_observables: all``). The config does not tell what a file holds. Those names
widen a copy of the table and do not change the seal, so the run keeps the table that it
was built with.

The data package and the learned components import this file. It is separate from
``registry`` because these scopes have no run to seal.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from neurde.fields.constants import TIME_KEYS, VECTOR_OBSERVABLES
from neurde.fields.variables.catalog import VariableCatalog, build_variable_catalog
from neurde.fields.variables.core import core_variables
from neurde.fields.variables.lag import unlagged
from neurde.fields.variables.spec import (
    VariableSpec,
    mesoscopic,
    observable,
    population,
)

_SCOPED = "scoped"
"""
The owner recorded on a scoped declaration.

A conflict message names it as the source.
"""


_CLOCK = {spec.name: spec for spec in core_variables()}


def _dist_spec(name: str) -> VariableSpec:
    return population(name, owner=_SCOPED, record=unlagged(name) == name)


def _observable_spec(name: str, *, D: int) -> VariableSpec:
    if name in TIME_KEYS:
        return replace(_CLOCK[name], owner=_SCOPED)
    return observable(
        name,
        D,
        owner=_SCOPED,
        vector=unlagged(name) in VECTOR_OBSERVABLES,
        record=unlagged(name) == name,
    )


def _mesoscopic_spec(name: str) -> VariableSpec:
    return mesoscopic(name, owner=_SCOPED, record=True)


def component_variables(
    *,
    spatial_ndim: int,
    dist_labels: tuple[str, ...] | list[str] = (),
    observable_labels: tuple[str, ...] | list[str] = (),
    mesoscopic_labels: tuple[str, ...] | list[str] = (),
) -> VariableCatalog:
    """
    Build the table of the names that one standalone component can write.

    Unlike the table of a run, a population here does not spawn an equilibrium of its
    own. A component that needs ``Feq`` asks for it by name. The table always holds the
    clock keys.

    Args:
        spatial_ndim: The number of spatial axes. A vector observable has this many
            components.
        dist_labels: The names of the populations.
        observable_labels: The names of the observables.
        mesoscopic_labels: The names of the mesoscopic variables.

    Returns:
        The table.
    """
    specs: list[VariableSpec] = []
    for name in dist_labels:
        specs.append(_dist_spec(name))
    for name in observable_labels:
        specs.append(_observable_spec(name, D=spatial_ndim))
    for key in TIME_KEYS:
        specs.append(_observable_spec(key, D=spatial_ndim))
    for name in mesoscopic_labels:
        specs.append(_mesoscopic_spec(name))
    seen: dict[tuple[str, str], VariableSpec] = {}
    for spec in specs:
        seen.setdefault((spec.partition, spec.name), spec)
    return build_variable_catalog(tuple(seen.values()))


def widened_for_bags(
    catalog: VariableCatalog,
    *,
    dists: Mapping[str, object] | None = None,
    mesoscopic: Mapping[str, object] | None = None,
    observables: Mapping[str, object] | None = None,
    spatial_ndim: int = 2,
) -> VariableCatalog:
    """
    Widen a catalog by the names that the bags of a loader hold.

    The result is a copy and the catalog stays as it was. The seal is what the run was
    built with, and a dataset that carries an extra observable does not change it.

    Args:
        catalog: The catalog to widen.
        dists: The population bag of the loader, by name. ``None`` for none.
        mesoscopic: The mesoscopic bag of the loader, by name. ``None`` for none.
        observables: The observable bag of the loader, by name. ``None`` for none.
        spatial_ndim: The number of spatial axes. A vector observable has this many
            components.

    Returns:
        *catalog* itself when it declares every name of the bags, else the widened copy.
    """

    def _names(bag: Mapping[str, object] | None) -> tuple[str, ...]:
        # TensorDict ``__iter__`` walks the batch dim; always use ``.keys()``.
        return () if bag is None else tuple(bag.keys())

    extra: list[VariableSpec] = []
    for name in _names(dists):
        if catalog.get(name, "dists") is None:
            extra.append(_dist_spec(name))
    for name in _names(mesoscopic):
        if catalog.get(name, "mesoscopic") is None:
            extra.append(_mesoscopic_spec(name))
    for name in _names(observables):
        if catalog.get(name, "observables") is None:
            extra.append(_observable_spec(name, D=spatial_ndim))
    if not extra:
        return catalog
    return catalog.with_variables(*extra)


__all__ = ["component_variables", "widened_for_bags"]
