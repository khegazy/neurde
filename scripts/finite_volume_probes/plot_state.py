# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Plot a state saved by ``run_case.py`` against the exact reference of its case.

The state comes from ``SAVE=`` or ``--save`` of ``run_case.py``. The script samples the
exact reference on the domain of the case, with the specific heat ratio of the case. It
draws the density, the velocity and the temperature. It prints the mass of the state and
the exact mass. Run it as::

    python scripts/finite_volume_probes/plot_state.py STATE.pt CASE OUT.png

The script is a separate file because it only reads a saved state and runs no case. It
composes the case for the length of its domain and its specific heat ratio.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import torch
from neurde.reference.group import sample_group_reference
from neurde.runtime.hydra.compose import compose_run_config

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> None:
    """Plot the saved state against the exact reference and print the masses."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path, help="observables saved by run_case.py")
    parser.add_argument("case", help="group/case_id of the exact reference")
    parser.add_argument("out", type=Path, help="figure to write")
    args = parser.parse_args()

    obs = torch.load(args.state, weights_only=True)
    rho = torch.as_tensor(obs["density"]).double().reshape(-1)
    T = torch.as_tensor(obs["temperature"]).double().reshape(-1)
    velocity = torch.as_tensor(obs["velocity"]).double()
    u = velocity.reshape(velocity.shape[1], -1)[0]
    t = float(torch.as_tensor(obs["time"]).reshape(-1)[0])
    n = rho.numel()
    run_config = compose_run_config(
        [f"sim={args.case}", "task=simulate", "launch=local", "launch.compile=false"]
    )
    length = float(run_config.simulation.discretization.spatial.length[0])
    gamma = float(run_config.simulation.physics.parameters.specific_heat_ratio)
    x = (torch.arange(n, dtype=torch.float64) + 0.5) * (length / n)
    group, case_id = args.case.split("/")
    ref = sample_group_reference(group, x, t, case_id=case_id, gamma=gamma)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, ours) in zip(
        axes, (("density", rho), ("velocity", u), ("temperature", T)), strict=True
    ):
        ax.plot(x, ours, lw=1, label="neurde")
        if ref is not None and name in ref:
            ax.plot(
                x, torch.as_tensor(ref[name]).reshape(-1), "k--", lw=1, label="exact"
            )
        ax.set_title(f"{name} t={t:.4g}")
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    dx = length / n
    exact_mass = float(torch.as_tensor(ref["density"]).sum()) * dx if ref else None
    print("mass", float(rho.sum()) * dx, "exact mass", exact_mass)


if __name__ == "__main__":
    main()
