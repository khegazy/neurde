# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/evaluation/eval_context.py`: the directories and checkpoint an eval run resolves.

Built through the public `build_eval_context` from a composed eval run whose run
directory is under ``tmp_path``: the weights a run names are the checkpoint it evaluates,
a run that names none is refused, and a numerical eval (numeric solvers, nothing to
load) gets no checkpoint tree.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from neurde.config.components.evaluation import ComponentEvalConfig
from neurde.config.components.metric_terms import EvalTerm, ShellBandParams
from neurde.evaluation import Metrics
from neurde.evaluation.eval_context import build_eval_context
from tests.support.cases import compose_case


def _checkpoint(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"checkpoint")
    return path


def test_the_weights_to_evaluate_are_the_newest_optimal_checkpoint_of_the_run_named(
    tmp_path: Path,
) -> None:
    run = tmp_path / "train_solver" / "seed-1"
    _checkpoint(run / "checkpoints" / "_save-optimal_step-0.pt")
    newest = _checkpoint(run / "checkpoints" / "_save-optimal_step-7.pt")
    run_cfg = compose_case(
        "testing/minimal",
        [
            f"paths.run_dir={tmp_path / 'eval'}",
            "model=learned_closure_mlp_f",
            f"weights.solver={run}",
        ],
        task="eval_solver",
    )

    assert build_eval_context(run_cfg).chkpt_path == newest


def test_a_collision_eval_reads_the_collision_weights(tmp_path: Path) -> None:
    weights = _checkpoint(tmp_path / "collision" / "weights.pt")
    run_cfg = compose_case(
        "testing/minimal_entropic",
        [
            f"paths.run_dir={tmp_path / 'eval'}",
            "model=entropic_mlp",
            f"weights.collision={weights}",
        ],
        task="eval_collision",
    )

    assert build_eval_context(run_cfg).chkpt_path == weights


@pytest.mark.parametrize(
    ("case", "model", "task"),
    [
        ("testing/minimal", "learned_closure_mlp_f", "eval_solver"),
        ("testing/minimal_entropic", "entropic_mlp", "eval_collision"),
    ],
)
def test_an_eval_of_trained_weights_with_none_named_is_refused(
    tmp_path: Path, case: str, model: str, task: str
) -> None:
    """Nothing is looked up beside the run: the eval says what it needs."""
    run_cfg = compose_case(
        case, [f"model={model}", f"paths.run_dir={tmp_path / 'eval'}"], task=task
    )

    with pytest.raises(ValueError, match="evaluates trained weights"):
        build_eval_context(run_cfg)


def test_a_numeric_collision_evaluated_alone_names_no_weights(tmp_path: Path) -> None:
    run_cfg = compose_case(
        "testing/minimal_weakly",
        [
            f"paths.run_dir={tmp_path / 'eval'}",
            "+model.collision.type=entropic",
            "+model.collision.method=newton",
            "+model.collision.input_dists=[F,Feq]",
        ],
        task="eval_collision",
    )

    ctx = build_eval_context(run_cfg)

    assert ctx.chkpt_path is None
    assert ctx.chkpt_dir is None


@pytest.mark.parametrize(
    ("task", "has_checkpoint_tree"),
    [
        pytest.param("eval_solver", True, id="eval_with_weights_creates_checkpoints"),
        pytest.param("eval_solver", False, id="eval_with_no_model_has_none"),
    ],
)
def test_only_a_task_with_weights_gets_a_checkpoint_directory(
    tmp_path: Path, task: str, has_checkpoint_tree: bool
) -> None:
    run_dir = tmp_path / "eval_job"
    weights = (
        [
            "model=learned_closure_mlp_f",
            f"weights.solver={_checkpoint(tmp_path / 'weights.pt')}",
        ]
        if has_checkpoint_tree
        else []
    )
    run_cfg = compose_case(
        "testing/minimal", [f"paths.run_dir={run_dir}", *weights], task=task
    )

    context = build_eval_context(run_cfg)

    assert (context.chkpt_dir is not None) is has_checkpoint_tree
    assert (run_dir / "checkpoints").exists() is has_checkpoint_tree
    assert "evaluate" in context.results_dirs
    assert "evaluate" in context.plot_dirs


def test_a_training_eval_block_parses_its_metrics_into_terms_the_metrics_object_reads() -> (
    None
):
    """The block was typed as bare output specs with no `params`, so building the
    metrics of a `training_eval` run raised AttributeError on the first term."""
    config = ComponentEvalConfig.model_validate(
        {
            "training_eval": {
                "evaluation": {
                    "relative_kinetic_energy": {"observables": ["velocity"]},
                    "shell_energy_high_k": {
                        "observables": ["velocity"],
                        "params": {"min_shell": 3},
                    },
                }
            },
            "evaluation": {"mse": {"observables": ["density"]}},
        }
    )

    block = config.training_eval
    assert block is not None and block.evaluation is not None
    assert all(isinstance(term, EvalTerm) for term in block.evaluation.values())
    shell = block.evaluation["shell_energy_high_k"].params
    assert isinstance(shell, ShellBandParams) and shell.min_shell == 3
    metrics = Metrics(block.evaluation, 2, True, torch.device("cpu"))
    assert set(metrics.metric_names) == {
        "relative_kinetic_energy",
        "shell_energy_high_k",
    }
    assert config.evaluation is not None and set(config.evaluation) == {"mse"}
