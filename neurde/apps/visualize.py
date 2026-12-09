# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Render a grouped rollout file in ``.h5`` or ``.bp`` format, as a Hydra app.

Run with ``python -m``, the app takes the file path as its first positional argument and
rewrites it to ``task.input_file=``. The app is standalone because it composes no
physics case and needs no run config, only the rollout file. It roots in
``configs/standalone/visualize.yaml``.
"""

from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig

from neurde.apps._launch import normalize_rollout_cli
from neurde.config.rollout_viz_models import RolloutVizRunConfig
from neurde.logging import NeurdeProcessLog
from neurde.runtime.hydra.app import hydra_app
from neurde.runtime.hydra.paths import ensure_hydra_env
from neurde.runtime.hydra.standalone import materialize_standalone_plain
from neurde.viz.rollout.run_from_config import visualize_rollout_from_viz_run

ensure_hydra_env()


@hydra_app("visualize", subdir="standalone")
def main(cfg: DictConfig) -> None:
    """
    Visualize the rollout file that ``task.input_file`` names.

    Args:
        cfg: The composed Hydra config of the standalone app.

    Raises:
        FileNotFoundError: If the path is neither a file nor a directory.
    """
    run_cfg = RolloutVizRunConfig.model_validate(materialize_standalone_plain(cfg))
    input_file = Path(run_cfg.task.input_file).expanduser().resolve()
    if not input_file.is_file() and not input_file.is_dir():
        raise FileNotFoundError(f"Rollout file not found: {input_file}")
    log = NeurdeProcessLog("neurde.visualize")
    visualize_rollout_from_viz_run(run_cfg, input_file, log=log)


if __name__ == "__main__":
    normalize_rollout_cli()
    main()
