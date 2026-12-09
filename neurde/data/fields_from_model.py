# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Materialize a ``Fields`` carrier from batch buckets at the boundary of a model.

The training and evaluation code, the training figures and
``SupervisedSample.live_input`` call it. The file is separate from ``sample.py`` because
it reads the solver and its field catalogs, which the sample classes do not import.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from neurde.fields import FieldValue
from neurde.fields.carrier import Fields
from neurde.simulation.access import solver_of

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel
    from neurde.solver.base import BaseSolver


def fields_from_model(
    model: DistributedNeurdeModel | BaseSolver,
    *,
    dists: Mapping[str, FieldValue] | None = None,
    mesoscopic: Mapping[str, FieldValue] | None = None,
    observables: Mapping[str, FieldValue] | None = None,
    obstacles: Mapping[str, FieldValue] | None = None,
    units: str,
) -> Fields:
    """
    Build a live ``Fields`` carrier from batch buckets at the model boundary.

    This is the preferred way to materialize a carrier (see
    ``docs/kinetic-theory/fields.qmd``). A solver builds the carrier with its own
    ``make_fields``. A bare component builds it from its ``field_catalog``. The
    component path registers a bag key that the catalog lacks through
    ``widened_for_bags`` before the assignment, and keeps the widened catalog on the
    component. This is intended for the ``all`` channels of a loader, which go beyond
    the declared ``input_observables``, and not for simulate ICs.

    Args:
        model: Host model or solver whose catalog backs the carrier.
        dists: Population tensors by name. ``None`` means none.
        mesoscopic: Mesoscopic tensors by name. ``None`` means none.
        observables: Observable tensors by name. ``None`` means none.
        obstacles: Obstacle tensors by name. ``None`` means none.
        units: Unit system the dataset wrote the tensors in. The carrier is tagged with
            it, so the model converts from the right place.

    Returns:
        The carrier that holds the tensors.
    """
    # A host builds its carrier through the solver, which owns the catalogs.
    from neurde.fields.variables.scoped import widened_for_bags
    from neurde.solver.base import BaseSolver

    core = solver_of(model)
    if isinstance(core, BaseSolver):
        return core.make_fields(
            dists=dists,
            mesoscopic=mesoscopic,
            observables=observables,
            obstacles=obstacles,
            units=units,
        )

    catalog = core.field_catalog
    # Dataset bags often include extras beyond the component's declared
    # ``input_observables``, such as the dataloader ``all`` channels against the
    # Learned closure feature list. Widening lets the assign succeed, and the model still
    # consumes only its configured channels. The widened table is kept on the
    # component, because the next batch off the same loader carries the same extras.
    spatial_ndim = core.context.grid.D
    catalog = widened_for_bags(
        catalog,
        dists=dists,
        mesoscopic=mesoscopic,
        observables=observables,
        spatial_ndim=spatial_ndim,
    )
    core.field_catalog = catalog
    return Fields.build(
        catalog=catalog,
        dists=dists,
        mesoscopic=mesoscopic,
        observables=observables,
        obstacles=obstacles,
        units=units,
        normalization_type="none",
    )
