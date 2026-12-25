# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
r"""
Check a composed run before submission: obstacles, dataset paths and config.

Run it locally before ``sbatch``, because it can ask a question at the terminal::

    python -m neurde.apps.check 'data=[acoustic/mvp]' model=learned_closure_mlp_f task=train_solver
    python -m neurde.apps.check sim=flow_around_objects/cylinder task=simulate \
        check_yes=true

A synthetic pretraining run (``task=train_component recipe=synthetic``) can also write the
panel it validates on. The panel holds the states that its sampling profile draws. Use
it for inspection or for ``scripts/calibrate_synthetic_sampling.py``::

    python -m neurde.apps.check sim=... model=learned_closure_mlp_g task=train_component \
        recipe=synthetic check_synthetic=/tmp/synthetic.h5

The app is separate from the task apps because it runs before a job and prompts at the
terminal, which a batch job cannot do. It requires ``task=``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from omegaconf import DictConfig

from neurde.apps._launch import build_run_config, normalize_case_cli_overrides
from neurde.config.common.discretization import resolve_discretization
from neurde.context.numeric import Numeric
from neurde.data.dataset_check import (
    prompt_continue_on_issues,
    verify_run_config,
)
from neurde.data.synthetic import export_synthetic_panel
from neurde.grid import SpatialGrid
from neurde.logging import NeurdeProcessLog
from neurde.obstacles.loader import load_case_obstacles
from neurde.runtime.hydra.app import hydra_app
from neurde.runtime.launch import announce_run_config
from neurde.runtime.run_checks import check_case_has_an_initializer


@hydra_app()
def main(cfg: DictConfig) -> None:
    """
    Compose the run, build its obstacles and verify its dataset paths.

    The run composes without the overrides ``check_yes`` and ``check_synthetic``, which
    the app reads first. With ``task=visualize`` the app prints that check does not
    apply and exits with status 0. With ``check_synthetic=<path>`` it writes the
    synthetic validation panel to that path. A wall or geometry that the solver
    cannot build fails here and not on the cluster, and so does a simulate case whose
    group registers no initial state for its id. If the dataset check finds a
    warning, the app asks whether to continue. It exits with status 1 when the check has
    an error or the answer is no. With ``check_yes=true`` it skips the question and
    exits with status 1 when an error remains.

    Args:
        cfg: The composed Hydra config, with the optional keys ``check_yes`` and
            ``check_synthetic``.
    """
    from omegaconf import OmegaConf, open_dict

    if OmegaConf.select(cfg, "task.name") == "visualize":
        print(
            "check does not apply to task=visualize; "
            "use python -m neurde.apps.visualize task.input_file=...",
            file=sys.stderr,
        )
        sys.exit(0)

    force = OmegaConf.select(cfg, "check_yes") is True
    synthetic_path = OmegaConf.select(cfg, "check_synthetic")
    with open_dict(cfg):
        cfg.pop("check_yes", None)
        cfg.pop("check_synthetic", None)
    run_cfg = build_run_config(cfg)
    announce_run_config(run_cfg)
    check_case_has_an_initializer(run_cfg)
    if synthetic_path is not None:
        written = export_synthetic_panel(
            run_cfg, Path(synthetic_path), logger=NeurdeProcessLog("neurde.check")
        )
        print(f"Wrote the synthetic validation panel to {written}")
    # A wall or geometry the solver cannot build fails here, not on the cluster.
    load_case_obstacles(
        run_cfg,
        SpatialGrid.from_config(
            resolve_discretization(run_cfg.simulation.discretization)
        ),
        Numeric(dtype=run_cfg.precision.torch_dtype, device=torch.device("cpu")),
    )
    result = verify_run_config(run_cfg)
    if force:
        if not result.ok:
            print("check_yes=true but errors remain; exiting.", file=sys.stderr)
            sys.exit(1)
        print("check_yes=true; skipping prompt.")
        return
    if not prompt_continue_on_issues(result):
        sys.exit(1)


if __name__ == "__main__":
    normalize_case_cli_overrides(description=__doc__ or "")
    main()
