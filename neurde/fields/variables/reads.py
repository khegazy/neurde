# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What a component reads from the carrier that it does not declare itself.

``ReadsVariables`` is the mixin that physics, collisions, equilibria
and time-scale closures inherit. The lattice solver and the reads audit test use it. It
is a separate file because a base shared by those packages can live in none of them.
"""

from __future__ import annotations


class ReadsVariables:
    """
    A component that reads variables that another component writes.

    A physics, a collision and an equilibrium share this class. Each
    lists in :attr:`reads` the observables and the scratch variables that it reads and
    does not declare in its own ``variables()``. It lists them by the name that it reads
    them under. They are also variables that some physics does not record. Examples are
    the stabilized time scale that a collision leaves and the shear ghost that the KBC
    collision writes. Another is the pressure that a physics may lack. The clock and
    what every physics records need not be listed. An equilibrium lists everything that
    it reads, which ``fixed_by`` relies on. The populations are the business of the
    population model (:class:`~neurde.kinetic.populations.PopulationModel`), so they are
    not listed. ``tests/solver/lbm/test_reads_audit.py`` steps the components and fails
    on a read that is none of these.

    The solver that steps the component checks the sets against the catalog that the run
    seals (:meth:`~neurde.fields.variables.catalog.VariableCatalog.refuse_unmet_reads`).
    A run in which nothing declares a name is refused when it is built and not on the
    first step. A component whose sets depend on its config sets them on the instance. A
    collision with a filter does so: its set holds the reads of its filter too.

    Attributes:
        reads: The names of the variables that the component reads and does not declare.
    """

    reads: frozenset[str] = frozenset()
