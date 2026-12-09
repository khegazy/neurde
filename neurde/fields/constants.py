# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The names of the partitions of a carrier and of the observables that need special care.

The file holds the partition names. It also holds the sets of observable names that
recording, normalization and viz treat specially: the clock keys, the vectors and the
axial vectors. ``neurde.io``, the calculators and the variables import it. It is a
separate file because a module that needs only the names cannot import the carrier. It
imports nothing from ``neurde.io``, so it makes no import cycle.
"""

from __future__ import annotations

from typing import Literal

CatalogPartition = Literal[
    "dists",
    "mesoscopic",
    "observables",
    "forcing",
    "obstacles",
    "boundary",
]
"""The partitions a run declares variables in (and the rollout records)."""

FieldPartition = CatalogPartition | Literal["dev"]
"""A carrier's partitions: the declared ones and ``dev``, the undeclared scratch."""

FIELD_PARTITIONS: tuple[FieldPartition, ...] = (
    "dists",
    "mesoscopic",
    "observables",
    "forcing",
    "obstacles",
    "boundary",
    "dev",
)

# Partitions that enter :class:`~neurde.fields.variables.catalog.VariableCatalog` and rollout IO.
CATALOG_PARTITIONS: tuple[CatalogPartition, ...] = (
    "dists",
    "mesoscopic",
    "observables",
    "forcing",
    "obstacles",
    "boundary",
)

# What the boundaries, obstacles and forcing produce each step. They are
# partitions rather than members of the classes that make them because something
# downstream reads them: the force a law and the IBM both contribute to, the
# masks the step and the recorder both want, the value a runtime-control track
# drove a face to.
SPATIAL_PARTITIONS: tuple[CatalogPartition, ...] = (
    "forcing",
    "obstacles",
    "boundary",
)

# Observables keys remapped to ``time/`` at record time (see io.rollout.layout).
# ``time_convection`` is the dimensionless convective clock (Phase 5 dual-clock);
# listed here so shell normalization treats it as dimensionless without importing
# ``neurde.io`` (circular-import risk).
TIME_KEYS = frozenset({"time", "dt", "time_convection", "time_index"})
# The clock of the frames that a surrogate steps through. A surrogate takes one recorded
# frame as one step, and the frames of a rollout are not a fixed number of solver steps
# or of time apart (an adaptive run takes a step of its own at each one). The dataset
# hands the surrogate the clock of the horizon of a sample as two tables: the time and
# the step count of every frame from the input to the last target. A step reads the
# interval to the next frame from the table at the step count of its state.
HORIZON_KEYS = frozenset({"horizon_time", "horizon_index"})
# Observable observables stored with a component axis on disk.
VECTOR_OBSERVABLES = frozenset({"velocity", "momentum_density", "magnetic_field"})
# Observable observables that are axial: the curl of a polar vector, whose sign a mirror
# flips (one channel in 2-D, one per axis in 3-D). Every other observable is a scalar or one
# of ``VECTOR_OBSERVABLES``.
AXIAL_OBSERVABLES = frozenset({"vorticity"})
