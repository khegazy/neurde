#!/usr/bin/env python3
# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
r"""
Print the analytical FLOP estimate of one training step from a Hydra case and task.

The script composes the run from the Hydra overrides on its command line. It needs a
``data=[...]`` override and a ``train_*`` task. For ``task=train_component`` the script prints
the forward FLOPs of the closure and the FLOPs of one training step. The step adds the
backward pass, which costs ``flops.backward_multiplier`` forward passes.
``learned_closure_forward_flops`` decides which closures have an estimate. For any other closure
or task the script prints a hint to read the ``flops/*`` metrics of a tracked training
run.

Example::

    python scripts/estimate_training_flops.py \
        'data=[flow_around_objects/cylinder]' model=learned_closure_mlp_g \
        task=train_component \
        task.population=G

The script is separate from the package because a person runs it before a training job
and no module imports it. The formulas are in ``neurde.simulation.flop_formulas``.
"""

from __future__ import annotations

import sys

from neurde.config.components.training import FlopEstimateConfig
from neurde.runtime.hydra.compose import compose_run_config
from neurde.simulation.flop_formulas import learned_closure_forward_flops


def main() -> None:
    """
    Compose the run from ``sys.argv`` and print its FLOP estimate.

    The batch size is 1 when the dataset sets none. The lattice has 9 velocities when
    the case sets no ``Q``.

    Raises:
        SystemExit: If neither ``data=`` nor ``sim=`` is given (status 2), if the task is not a
            ``train_*`` task, or if the dataset has no ``spatial_resolution``.
    """
    overrides = sys.argv[1:]
    # A training run names its datasets. A synthetic stream names its case.
    if not any(o.startswith(("data=[", "sim=")) for o in overrides):
        print(
            "Usage: python scripts/estimate_training_flops.py "
            "'data=[<group>/<case>]' model=<model> task=train_component [task.population=G]",
            file=sys.stderr,
        )
        sys.exit(2)

    run_cfg = compose_run_config(overrides)
    task = run_cfg.task
    if not task.name.startswith("train_"):
        raise SystemExit(f"task must be a train_* task, got {task.name!r}")

    loop = task.train.loop
    flop_cfg = (loop.flops if loop else None) or FlopEstimateConfig()
    batch_size = int(task.train.dataset.batch_size or 1)
    spatial = task.train.dataset.spatial_resolution
    if spatial is None:
        raise SystemExit(
            "task.train.dataset.spatial_resolution is required for FLOP estimates "
            "(set data_tier or an explicit spatial_resolution override)."
        )
    spatial_shape = tuple(int(x) for x in spatial)
    n_spatial = batch_size
    for dim in spatial_shape:
        n_spatial *= int(dim)

    model_type = run_cfg.task.name.removeprefix("train_")
    if model_type == "learned_closure":
        dist = task.population
        learned_closure_cfg = run_cfg.equilibrium_closures[dist].model_dump()
        q = int(getattr(run_cfg.simulation.lattice, "Q", 9) or 9)
        fwd, suffix, extras = learned_closure_forward_flops(
            learned_closure_cfg,
            n_spatial_points=n_spatial,
            spatial_shape=spatial_shape,
            batch_size=batch_size,
            lattice_q=q,
        )
        if suffix is None:
            print(
                f"Use training with tracking for {learned_closure_cfg.get('type')!r} architectures; "
                "quick estimate supports MLP / learned_equilibrium (mlp, cnn_lambda)."
            )
            return
        print(f"sim={run_cfg.simulation_name} task={task.name} population={dist}")
        print(f"spatial_shape={spatial_shape} batch_size={batch_size}")
        print(f"learned_closure_{dist} forward_flops={fwd} ({suffix})")
        if extras:
            print(f"  components={extras}")
        bwd = int(fwd * flop_cfg.backward_multiplier)
        print(f"train_step_flops≈{fwd + bwd}")
        return

    print(
        "For solver/collision/FNO estimates, run training with W&B/MLflow and "
        "inspect flops/* metrics logged at startup and each epoch."
    )


if __name__ == "__main__":
    main()
