# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
r"""
Hermite content of a window of cells after each reframe.

For every population the probe forms ``c = (v_n - u_n) / sqrt(T)`` on the nodes of each
cell. Here ``v_n`` is the node velocity and ``u_n`` the cell velocity, both along the
first axis. Each sum below runs over the nodes, and ``a0`` is the sum of ``f`` over the
nodes. The probe reports four numbers over the window:

* the largest absolute value of ``a2 = sum f (c^2 - 1) / a0``, the normal temperature
  anisotropy,
* the largest absolute value of ``a3 = sum f (c^3 - 3c) / a0``, the normal heat flux,
* the smallest node of ``f`` over ``rho``,
* the largest number of negative nodes in a cell.

The probe also reports the smallest ``rho`` and ``T``. It writes one line for each
accepted trial every ``EVERY`` steps (default 1) and one for each refused trial, through
the logger of the run. Run it as::

    DEVICE=cuda CELLS=392:409 [EVERY=10] \
        python scripts/finite_volume_probes/hermite_content.py CASE STEPS [override ...]

The probe is a separate file because it reads one hook of the observer. ``run_case.py``
holds what every probe shares.
"""

from __future__ import annotations

import os

import torch
from neurde.fields import Fields
from neurde.logging import NeurdeProcessLog
from neurde.solver.finite_volume.diagnostics.stats import StepFailureSnapshot
from neurde.solver.finite_volume.solver import FiniteVolumeSolver
from scripts.finite_volume_probes.run_case import PassiveObserver, main


class HermiteContent(PassiveObserver):
    """
    A passive observer that logs the Hermite content of the candidate of each trial.

    Args:
        solver: The solver that the observer reads.
        logger: The logger that receives the lines.
        window: The slice of cells that the probe reports on.
        every: Log every ``every``-th accepted step. A refused trial is always logged.

    Attributes:
        row: The text of the latest content line, set after each reframe and logged by
            ``on_trial``.
    """

    def __init__(
        self,
        solver: FiniteVolumeSolver,
        logger: NeurdeProcessLog,
        *,
        window: slice,
        every: int,
    ) -> None:
        self.solver = solver
        self.logger = logger
        self.window = window
        self.every = every
        self.row = ""

    def after_reframe(self, fields: Fields) -> None:
        """
        Compute the Hermite content of the window for the candidate of the trial.

        Args:
            fields: The solver's carrier, holding the candidate.
        """
        obs = fields.observables
        u, T, rho = obs["velocity"], obs["temperature"], obs["density"]
        nodes = self.solver.kinetics.population_velocities(u, T)
        win = self.window
        parts = []
        for label in self.solver.physics.populations.labels:
            f = fields.dists[label]  # (B, Q, nx)
            c = (nodes[label][:, :, 0] - u[:, 0:1]) / torch.sqrt(T)
            a0 = f.sum(dim=1)
            a2 = (f * (c**2 - 1)).sum(dim=1) / a0
            a3 = (f * (c**3 - 3 * c)).sum(dim=1) / a0
            negative = (f < 0).float().sum(dim=1)
            parts.append(
                f"{label}: |a2|max={float(a2[0, win].abs().max()):.3g} "
                f"|a3|max={float(a3[0, win].abs().max()):.3g} "
                f"fmin/rho={float((f[0, :, win].min(dim=0).values / rho[0, 0, win]).min()):.3g} "
                f"neg={int(negative[0, win].max())}"
            )
        self.row = (
            f"rho_min={float(rho[0, 0, win].min()):.3g} "
            f"T_min={float(T[0, 0, win].min()):.3g}  " + " | ".join(parts)
        )

    def on_trial(
        self,
        fields: Fields,
        accepted: bool,
        dt: float,
        failure: StepFailureSnapshot | None,
    ) -> None:
        """
        Log the latest content line with the status of the trial.

        The line carries the accepted step count plus one, because the host counts a
        step when it returns. It is marked ``REFUSED`` for a refused trial. An accepted
        trial that is not an ``every``-th step logs nothing.

        Args:
            fields: The solver's carrier.
            accepted: Whether the trial was accepted.
            dt: The step size of the trial.
            failure: The snapshot of the failing cell of a refused trial. The probe
                ignores it.
        """
        # The host counts a step when it returns, so this trial is the next one.
        step = self.solver.rollout_stats.accepted_steps + 1
        if accepted and step % self.every:
            return
        status = f"A={step:4d}" if accepted else f"A={step:4d} REFUSED"
        self.logger.info("[hermite] %s %s", status, self.row)


def observe(solver: FiniteVolumeSolver, logger: NeurdeProcessLog) -> HermiteContent:
    """
    Build the Hermite-content probe from the environment.

    The function reads ``CELLS`` as ``lo:hi`` (default ``392:409``) and ``EVERY``
    (default 1).

    Args:
        solver: The solver to observe.
        logger: The logger of the run.

    Returns:
        The observer.
    """
    lo, hi = (int(x) for x in os.environ.get("CELLS", "392:409").split(":"))
    return HermiteContent(
        solver,
        logger,
        window=slice(lo, hi),
        every=int(os.environ.get("EVERY", "1")),
    )


if __name__ == "__main__":
    main(observe, __doc__ or "")
