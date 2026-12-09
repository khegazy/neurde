# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Build a lower-resolution rollout tier from a case's full tier, as a Hydra app.

The app records the result of the run in ``run_result.json``. Each task is its own
app. The Slurm submitters and the campaigns launch an app by module name. The default
task is ``coarse_grain``.
"""

from __future__ import annotations

import time

from omegaconf import DictConfig

from neurde.apps._launch import (
    build_run_config,
    normalize_case_cli_overrides,
    write_app_result,
)
from neurde.data.coarse_graining.from_run import coarse_grain_config_for_run
from neurde.data.coarse_graining.pipeline import coarse_grain_data
from neurde.logging import NeurdeProcessLog
from neurde.runtime.hydra.app import hydra_app
from neurde.runtime.launch import announce_run_config


@hydra_app()
def main(cfg: DictConfig) -> None:
    """
    Coarse-grain the data of the case and record the run result.

    The app records a failure in the run result and raises it again.

    Args:
        cfg: The composed Hydra config.

    Raises:
        ValueError: If the task of the run is not ``coarse_grain``.
    """
    run_cfg = build_run_config(cfg, apply_resume=False)
    if run_cfg.task.name != "coarse_grain":
        raise ValueError(f"task must be coarse_grain, got {run_cfg.task.name}")
    NeurdeProcessLog("neurde.coarse_grain")
    announce_run_config(run_cfg)
    started = time.perf_counter()
    try:
        coarse_grain_data(coarse_grain_config_for_run(run_cfg))
    # Top-level handler: records the failure, then re-raises.
    except Exception as exc:
        write_app_result(run_cfg, started=started, error=str(exc))
        raise
    write_app_result(run_cfg, started=started)


if __name__ == "__main__":
    normalize_case_cli_overrides(default_task="coarse_grain", description=__doc__ or "")
    main()
