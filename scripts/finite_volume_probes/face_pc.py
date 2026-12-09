# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
r"""
Convergence of the face predictor-corrector, per face pass.

The probe writes one line for each spatial axis of every trial. The line has the faces
of the pass and the ``unbridged`` faces, which no frame bridged and whose flux is the
kinetic split one. It has the ``unconverged`` faces, which still iterate when the rounds
end, and the rounds taken. It ends with the indices of the unbridged faces, the first
``MAX_FACES`` (default 16). An index is a position in the face-canonical strip, which is
the face index of a one-dimensional run. The probe reads the face pass result that the
solver hands to its observer. Run it as::

    DEVICE=cuda [EVERY=10] [ONLY_UNBRIDGED=1] [MAX_FACES=16] \
        python scripts/finite_volume_probes/face_pc.py CASE STEPS [override ...]

``EVERY`` thins the lines to every n-th trial step. ``ONLY_UNBRIDGED`` keeps the passes
that have an unbridged face.

The probe is a separate file because it reads one hook of the observer. ``run_case.py``
holds what every probe shares. ``tests/solver/finite_volume/test_finite_volume_probes.py`` imports the
class.
"""

from __future__ import annotations

import os

from neurde.fields import Fields
from neurde.logging import NeurdeProcessLog
from neurde.solver.finite_volume.solver import FiniteVolumeSolver
from neurde.solver.finite_volume.transport.dugks.face_pass import FacePassFluxResult
from scripts.finite_volume_probes.run_case import PassiveObserver, main


class FacePcConvergence(PassiveObserver):
    """
    A passive observer that logs how each face pass of the run converged.

    Args:
        solver: The solver that the observer reads. Its accepted step count numbers the
            trials.
        logger: The logger that receives the lines.
        every: Log every ``every``-th trial step. A value of 1 logs every trial.
        only_unbridged: If true, log only the passes that have an unbridged face.
        max_faces: The number of unbridged face indices to print.
    """

    def __init__(
        self,
        solver: FiniteVolumeSolver,
        logger: NeurdeProcessLog,
        *,
        every: int,
        only_unbridged: bool,
        max_faces: int,
    ) -> None:
        self.solver = solver
        self.logger = logger
        self.every = every
        self.only_unbridged = only_unbridged
        self.max_faces = max_faces

    def after_face_pass(
        self, fields: Fields, axis: int, result: FacePassFluxResult
    ) -> None:
        """
        Log the convergence of the face pass over one axis.

        The line carries the trial step, the axis, the faces, the unbridged faces, the
        unconverged faces, the rounds and the first ``max_faces`` unbridged indices. The
        trial step is the accepted step count plus one, because the host counts a step
        when it returns.

        Args:
            fields: The solver's carrier.
            axis: The spatial axis of the face pass.
            result: The fluxes and the corrector state of the pass.

        Raises:
            RuntimeError: If the face pass has no corrector result.
        """
        pc = result.pc
        if pc is None:
            raise RuntimeError("the face pass returned no corrector result")
        trial_step = self.solver.rollout_stats.accepted_steps + 1
        if trial_step % self.every:
            return
        faces = pc.bar_state.observables["temperature"].numel()
        positions = [] if pc.unbridged is None else pc.unbridged.nonzero()[:, 2:]
        if self.only_unbridged and not len(positions):
            return
        shown = [int(p[0]) if len(p) == 1 else tuple(p.tolist()) for p in positions]
        self.logger.info(
            "[face_pc] step=%d axis=%d faces=%d unbridged=%d unconverged=%d "
            "rounds=%d unbridged_at=%s%s",
            trial_step,
            axis,
            faces,
            len(positions),
            pc.unconverged,
            pc.rounds,
            shown[: self.max_faces],
            " ..." if len(shown) > self.max_faces else "",
        )


def observe(solver: FiniteVolumeSolver, logger: NeurdeProcessLog) -> FacePcConvergence:
    """
    Build the face-corrector probe from the environment.

    The function reads ``EVERY`` (default 1), ``ONLY_UNBRIDGED`` (default unset) and
    ``MAX_FACES`` (default 16).

    Args:
        solver: The solver to observe.
        logger: The logger of the run.

    Returns:
        The observer.
    """
    return FacePcConvergence(
        solver,
        logger,
        every=int(os.environ.get("EVERY", "1")),
        only_unbridged=bool(os.environ.get("ONLY_UNBRIDGED")),
        max_faces=int(os.environ.get("MAX_FACES", "16")),
    )


if __name__ == "__main__":
    main(observe, __doc__ or "")
