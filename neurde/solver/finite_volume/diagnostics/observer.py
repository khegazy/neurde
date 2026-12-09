# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The per-step observer of a finite-volume solver: a read-only view of a trial's phases.

The file holds the :class:`StepObserver` protocol. It is a separate file because the
solver and the transport base import the protocol, and its implementations are in
``scripts/finite_volume_probes`` and in tests. A diagnostic that wants the state in the middle of a step installs an
observer on the solver, and does not patch the methods of the solver.

Such a state is the Hermite content of the cells after the reframe, the convergence of
the face corrector, or the cell a refused trial failed in. The solver calls the hooks from
its host-level step script, outside every compiled region. It does nothing when no
observer is installed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.solver.finite_volume.diagnostics.stats import StepFailureSnapshot
    from neurde.solver.finite_volume.step.step_scratch import StepScratch
    from neurde.solver.finite_volume.transport.dugks.face_pass import FacePassFluxResult


class StepObserver(Protocol):
    """
    What a solver tells an observer, in the order a trial runs.

    Every hook only reads. The ``fields`` and the phase result are the solver's own
    objects and not copies, so an observer that writes to them changes the run.

    Hook order of one trial (``FiniteVolumeSolver``)::

        after_collide
        after_face_pass(axis=a)    once per spatial axis, in axis order
        after_reframe
        on_trial                   accepted, or refused and restored

    A refused trial calls the same four hooks. The next trial calls them again from the
    restored state. Hence ``on_trial`` separates one trial from the next.
    """

    def after_collide(self, fields: Fields, scratch: StepScratch) -> None:
        """
        Observe the trial after the collide.

        The collide has staged the collided populations (``scratch.collided``) and the
        transport's prepared populations (``scratch.prepared``, the DUGKS bar-plus). It has
        stashed the old frame (``scratch.old_velocity``, ``scratch.old_temperature``).
        The ``fields`` are still the accepted state at ``t^n``, and their ``dists`` are the
        tilde populations.

        Args:
            fields: The solver's carrier.
            scratch: The scratch of the trial.
        """

    def after_face_pass(
        self, fields: Fields, axis: int, result: FacePassFluxResult
    ) -> None:
        """
        Observe the trial after the face pass over spatial axis *axis*.

        The ``result`` holds the fluxes of every population into the low and the high cell
        of each face. These are ``flux0`` and ``flux1``, by label, in the storage layout of
        ``fields``. It also holds the corrector that produced them, ``result.pc``. That
        holds the converged bar state, the faces no frame bridged, the rounds taken and
        the faces still iterating at the end. The masks of ``result.pc`` are in the
        face-canonical layout, which is the storage layout of a one-dimensional run. The
        ``fields`` are still the state at ``t^n``.

        Args:
            fields: The solver's carrier.
            axis: The spatial axis of the face pass.
            result: The fluxes and the corrector state of the pass.
        """

    def after_reframe(self, fields: Fields) -> None:
        """
        Observe the trial after the reframe.

        The post-advect observables of the step are final. ``fields.dists`` holds the advected
        populations after the reframe. These are the tilde
        populations of ``t^{n+1}``, the candidate. ``fields.observables`` holds the density,
        velocity, temperature and pressure of the candidate. The trial has not been judged.

        Args:
            fields: The solver's carrier, holding the candidate.
        """

    def on_trial(
        self,
        fields: Fields,
        accepted: bool,
        dt: float,
        failure: StepFailureSnapshot | None,
    ) -> None:
        """
        Observe the trial after the judgement of its step size *dt*.

        When the trial is accepted, ``fields`` is the committed state. ``rollout_stats``
        does not count the step yet, because the host counts it when the step returns.
        When the trial is refused, ``fields`` is restored to ``t^n`` and the CFL number
        has been halved. Then *failure* is the cell that the trial failed in. It is
        ``None`` when the run does not capture failures
        (``case.solver.stabilizer_telemetry``).

        Args:
            fields: The solver's carrier.
            accepted: Whether the trial was accepted.
            dt: The step size of the trial.
            failure: The snapshot of the failing cell of a refused trial.
        """


__all__ = ["StepObserver"]
