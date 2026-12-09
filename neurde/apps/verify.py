# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Run the analytic or paper verification protocol of a case, as a Hydra app.

The app exits with status 1 when the report fails. It is its own app because
verification is a task with its own config, and the ``neurde.verification`` package
drives it. The default task is ``verify``.
"""

from __future__ import annotations

import sys

from omegaconf import DictConfig

from neurde.apps._launch import (
    build_run_config,
    normalize_case_cli_overrides,
)
from neurde.logging import NeurdeProcessLog
from neurde.runtime.hydra.app import hydra_app
from neurde.runtime.launch import init_launch
from neurde.verification.run import run_verification


@hydra_app()
def main(cfg: DictConfig) -> None:
    """
    Run the verification of the case.

    The app sets the default dtype of torch to the dtype of the run before it verifies.
    It exits with status 1 when the report does not pass.

    Args:
        cfg: The composed Hydra config.

    Raises:
        ValueError: If the task of the run is not ``verify``.
    """
    import torch

    run_cfg = build_run_config(cfg)
    if run_cfg.task.name != "verify":
        raise ValueError(f"task must be verify, got {run_cfg.task.name}")
    process_config, model_dtype = init_launch(run_cfg)
    torch.set_default_dtype(model_dtype)
    log = NeurdeProcessLog("neurde.apps.verify", process_config)
    report = run_verification(run_cfg, process_config, logger=log)
    if not report.passed:
        sys.exit(1)


if __name__ == "__main__":
    normalize_case_cli_overrides(default_task="verify", description=__doc__ or "")
    main()
