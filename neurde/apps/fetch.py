# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Download the external files of a case into the cache ahead of the run.

Use it on a node that has a network, with a cache that the job shares
(``NEURDE_CACHE_DIR``), and then submit the job::

    python -m neurde.apps.fetch sim=acoustic/xia-marmousi

The app is separate from the simulate app because a job on a node with no network cannot
download. The default task is ``simulate``.
"""

from __future__ import annotations

from omegaconf import DictConfig

from neurde.apps._launch import build_run_config, normalize_case_cli_overrides
from neurde.context.assets import fetch
from neurde.runtime.hydra.app import hydra_app


@hydra_app()
def main(cfg: DictConfig) -> None:
    """
    Download each asset of the case and print the path of its cached file.

    Args:
        cfg: The composed Hydra config.
    """
    run_cfg = build_run_config(cfg)
    if not run_cfg.simulation.assets:
        print(f"{run_cfg.simulation.id} reads no external files.")
    for name, spec in run_cfg.simulation.assets.items():
        print(f"{name}: {fetch(spec)}")


if __name__ == "__main__":
    normalize_case_cli_overrides(default_task="simulate", description=__doc__ or "")
    main()
