# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold the carrier of a refined patch between steps as a checkpointed component.

The solver of the run steps the coarse carrier and checkpoints it. What the patch holds belongs to
the refinement, so it is a component like the warm start of a closure
(:class:`~neurde.solver.base.protocols.ComponentState`). A checkpoint carries it and a
resume puts it back. A rollout that is not a resume starts without one and seeds it from
the coarse level. The file is separate from ``hierarchy.py``, which imports it, so that
the checkpoint carrier stays apart from the stepping logic.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from neurde.normalization import SOLVER_UNITS

if TYPE_CHECKING:
    import torch

    from neurde.fields import Fields
    from neurde.solver.base.kinetic_solver import KineticSolver


class PatchState:
    """
    The carrier of the patch's solver, ``None`` until the rollout seeds it.

    Args:
        solver: The solver of the patch.

    Attributes:
        solver: The solver of the patch.
        fields: The carrier of the patch. ``None`` until the rollout seeds it.
    """

    def __init__(self, solver: KineticSolver) -> None:
        self.solver = solver
        self.fields: Fields | None = None

    def checkpoint_state(self) -> dict[str, Any] | None:
        """
        Return what a resume puts back.

        Returns:
            The patch's populations, mesoscopic fields and observables, in the solver's
            units. ``None`` while the patch has no carrier.
        """
        if self.fields is None:
            return None
        return {
            "dists": dict(self.fields.dists),
            "mesoscopic": dict(self.fields.mesoscopic),
            "observables": dict(self.fields.observables),
        }

    def load_checkpoint_state(self, raw: Mapping[str, Any]) -> None:
        """
        Restore the carrier of the patch from a checkpoint.

        Args:
            raw: The mapping that :meth:`checkpoint_state` wrote.
        """
        self.fields = self.solver.make_fields(
            dists=raw["dists"],
            mesoscopic=raw["mesoscopic"],
            observables=raw["observables"],
            units=SOLVER_UNITS,
        )

    def localize_state(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> None:
        """
        Do nothing, because a refined run is not decomposed.

        There is no sub-domain to cut the state down to.

        Args:
            fn: The slicing function of the rank. This class ignores it.
        """
        del fn

    def reset_state(self) -> None:
        """Drop the carrier, so that the next rollout seeds it again."""
        self.fields = None
