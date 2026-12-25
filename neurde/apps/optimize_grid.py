# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Derive a case's grid from its physics into ``optimal_grid.yaml``, as a Hydra app.

Run it once for each case that authors a ``discretization.optimal`` block, before
simulate, train or eval::

    python -m neurde.apps.optimize_grid sim=<group>/<case_id>

The app writes ``<run_dir>/optimal_grid.yaml``. It also writes the preprocessing file
``simulations/<group>/preprocessing/<case_id>/optimal_grid.yaml``, which every other app
merges into the case at compose. See ``docs/campaigns/optimize-grid.qmd``.

The app is a separate preprocessing app because the other apps refuse to derive a grid
inside a run. They read this file instead.
"""

from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig

from neurde.apps._launch import build_run_config, normalize_case_cli_overrides
from neurde.logging import NeurdeProcessLog
from neurde.runtime.hydra.app import hydra_app
from neurde.runtime.hydra.optimal_grid import (
    MARKER_KEY,
    OPTIMAL_GRID_FILENAME,
    optimal_grid_document,
    write_optimal_grid,
)
from neurde.runtime.launch import announce_run_config
from neurde.runtime.optimize_grid import optimize_grid_for_run


@hydra_app()
def main(cfg: DictConfig) -> None:
    """
    Derive the grid, write it to the run directory and to the case's preprocessing file.

    The compose step of this task sets the marker that names the preprocessing file and
    the fingerprint that the other apps check. The app writes the preprocessing file
    only if ``task.write_preprocessing`` is true.

    Args:
        cfg: The composed Hydra config, with the marker key that the compose step sets.

    Raises:
        ValueError: If the task of the run is not ``optimize_grid``.
    """
    run_cfg = build_run_config(cfg, apply_resume=False)
    if run_cfg.task.name != "optimize_grid":
        raise ValueError(f"task must be optimize_grid, got {run_cfg.task.name}")
    logger = NeurdeProcessLog("neurde.optimize_grid")
    announce_run_config(run_cfg)

    plan = optimize_grid_for_run(run_cfg, logger=logger)
    # Set by the compose step for this task: where the other apps will look,
    # and the fingerprint they will check.
    marker = cfg[MARKER_KEY]
    document = optimal_grid_document(
        plan, simulation_name=run_cfg.simulation_name, fingerprint=marker["fingerprint"]
    )
    assert run_cfg.paths.run_dir is not None
    written = [
        write_optimal_grid(
            document, Path(run_cfg.paths.run_dir) / OPTIMAL_GRID_FILENAME
        )
    ]
    if run_cfg.task.write_preprocessing:
        written.append(write_optimal_grid(document, Path(marker["file"])))

    spatial = document["discretization"]["spatial"]
    temporal = document["discretization"]["temporal"]
    logger.info_dict(
        f"optimize_grid: derived grid for {run_cfg.simulation_name}",
        {
            "spatial": spatial,
            "temporal": temporal,
            "characteristic_scales": document["units"]["characteristic_scales"],
            "lattice": document["lattice_block"],
            "written": [str(path) for path in written],
        },
    )


if __name__ == "__main__":
    normalize_case_cli_overrides(
        default_task="optimize_grid", description=__doc__ or ""
    )
    main()
