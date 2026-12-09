# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Run the periodic-flow diagnostics on a grouped rollout file, as a Hydra app.

Run with ``python -m`` or as the ``neurde-analyze-flow`` console script, the app takes
the rollout path (``.h5``, ``.hdf5`` or ``.bp``) as its first positional argument and
rewrites it to ``task.input_file=``. Both start at :func:`entry`. The app is standalone
because it composes no physics case. It roots in
``configs/standalone/analyze_periodic_flow.yaml``.
"""

from __future__ import annotations

from omegaconf import DictConfig

from neurde.apps._launch import normalize_rollout_cli
from neurde.config.periodic_flow_analyze_models import PeriodicFlowAnalyzeRunConfig
from neurde.diagnostics.periodic.run import run_periodic_flow_analysis
from neurde.runtime.hydra.app import hydra_app
from neurde.runtime.hydra.paths import ensure_hydra_env
from neurde.runtime.hydra.standalone import materialize_standalone_plain

ensure_hydra_env()


@hydra_app("analyze_periodic_flow", subdir="standalone")
def main(cfg: DictConfig) -> None:
    """
    Run the periodic-flow analysis of the rollout that ``task.input_file`` names.

    Args:
        cfg: The composed Hydra config of the standalone app.
    """
    run_cfg = PeriodicFlowAnalyzeRunConfig.model_validate(
        materialize_standalone_plain(cfg)
    )
    run_periodic_flow_analysis(run_cfg.task, plots=run_cfg.plots)


def entry() -> None:
    """Run the app from the command line, with a positional rollout path allowed."""
    normalize_rollout_cli()
    main()


if __name__ == "__main__":
    entry()
