# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The backup that a trial of the finite-volume time stepping rolls back to.

The trial loop in ``policy.py`` and the forcing corrector in ``forcing/time.py`` both
import it, so it sits apart from the policy.

The backup holds the accepted ``t^n`` state, the populations and the observables. A
rejected trial can roll back to it without advancing time. The backup is an
implementation detail of the adaptive trial loop. The paper has no counterpart.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from neurde.fields import Fields

Tensor = torch.Tensor

CLOCK_KEYS = ("time", "dt", "time_index")
"""The rollout clock, which the host advances and a refused trial never touches."""


@dataclass
class TrialBackup:
    """
    The core physics of the cells that a trial backs up for a rollback.

    The backup is a :class:`~neurde.fields.Fields` subset. It holds the core populations
    (*dist_keys*, the advected labels of the solver) and *every* observable tensor except
    the clock. A physics can carry the pressure, the magnetic field or the internal energy
    beside the temperature. For example, ``compressible_mhd`` reads the observable itself in
    ``get_pressure``. Without those observables, a retry would start from the pressure of the
    candidate that the trial refused.

    Args:
        core: The cloned populations and observables.
        dist_keys: The labels of the cloned populations.
    """

    core: Fields
    dist_keys: tuple[str, ...]

    @classmethod
    def from_fields(
        cls,
        *,
        fields: Fields,
        dist_keys: tuple[str, ...],
    ) -> TrialBackup:
        """
        Clone the live fields into a backup.

        Args:
            fields: The live fields. The call does not change them.
            dist_keys: The labels of the populations to clone.

        Returns:
            The backup of the populations and of every observable tensor except the clock.
        """
        observables = tuple(
            key
            for key, value in fields.observables.items()
            if key not in CLOCK_KEYS and torch.is_tensor(value)
        )
        return cls(
            core=fields.clone_subset(dists=dist_keys, observables=observables),
            dist_keys=dist_keys,
        )

    def restore_fields(self, *, fields: Fields) -> None:
        """
        Write the backup back into the buckets of *fields*.

        The call does not clear the flux bookkeeping. A caller uses
        :meth:`~neurde.solver.finite_volume.timestepping.policy.FiniteVolumeTimeStepping.restore_backup` for
        that.

        Args:
            fields: The fields to restore. The call updates them in place.
        """
        fields.restore_subset(
            self.core,
            dists=self.dist_keys,
            observables=tuple(self.core.observables.keys()),
        )
