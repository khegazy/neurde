# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Write the example configs of each paper: one file for each step of one of its runs.

A run of an app is composed from a simulation, a model, a recipe and presets, so to see
which blocks a step uses means to open them all. ``experiments/<paper>/`` holds one file
for each step, ``simulate.yaml``, ``pretrain.yaml``, ``train.yaml`` and ``eval.yaml``.
Each writes out the blocks that its step is about and inherits the rest from
``configs/base.yaml``. Each is a Hydra config of its own::

    python -m neurde.apps.train --config-dir experiments/<paper> --config-name train

Each file is one point of a stage of the paper's ``pipeline.yaml`` (:data:`EXAMPLES`), and
composes to the run that this point composes to, which ``tests/experiments`` checks::

    python scripts/experiment_examples.py            # rewrite every file
    python scripts/experiment_examples.py --check    # fail if one is stale

It is a script because it writes the files of the repository's papers and no module of
the package calls it. The prettier hook of ``.pre-commit-config.yaml`` skips the files.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from neurde.campaigns.common.launchers import TrialRunner
from neurde.campaigns.grid.manifest import GridManifest
from neurde.campaigns.grid.plan import plan_pipeline
from neurde.campaigns.grid.schema import PipelineConfig, load_pipeline
from neurde.config.project import Project
from neurde.config.simulation_models import SIMULATION_KEYS
from neurde.runtime.hydra.compose import compose_hydra, finalize_composed_cfg
from neurde.runtime.hydra.overrides import rewrite_overrides
from neurde.runtime.hydra.paths import ensure_hydra_env
from neurde.runtime.hydra.recorded_case import planned_datasets
from omegaconf import DictConfig, OmegaConf

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
WIDTH = 92


@dataclass(frozen=True)
class Step:
    """
    One example file of a paper.

    Args:
        app: The app that runs the file.
        stage: The pipeline stage that the file is a point of.
        blocks: The root keys that the file writes out, in this order. A key that the
            run does not have is left out.
        what: What the step does, in one or two sentences.
        needs: What the pipeline gives the run at launch and the file does not carry.
        required: The entries of ``weights`` that the file leaves for the command line
            to set. The app does not start without them.
    """

    app: str
    stage: str
    blocks: tuple[str, ...]
    what: str
    needs: tuple[str, ...] = ()
    required: tuple[str, ...] = ()


@dataclass(frozen=True)
class Example:
    """
    The steps of one paper's example, all on one simulation.

    Args:
        point: The parameters that pick the point of each stage.
        steps: The files, by name without ``.yaml``.
    """

    point: dict[str, object]
    steps: dict[str, Step]


SIMULATION_BLOCKS = (
    "group",
    "id",
    "features",
    "units",
    "N_simulations",
    "physics",
    "lattice",
    "collision",
    "equilibrium_closure",
    "discretization",
    "boundary_conditions",
    "initial_conditions",
    "obstacles",
    "solver",
    "subgrid",
)
TRAINING_BLOCKS = ("data", "model", "task", "optimizer", "scheduler")

EXAMPLES: dict[str, Example] = {
    "neural_equilibria": Example(
        point={"sim": "sod/subsonic"},
        steps={
            "simulate": Step(
                app="simulate",
                stage="data",
                blocks=SIMULATION_BLOCKS,
                what="Make the data: the subsonic Sod shock tube.",
            ),
            "pretrain": Step(
                app="train",
                stage="pretrain",
                blocks=TRAINING_BLOCKS,
                what=(
                    "Fit the closure of G alone to the equilibria of the training "
                    "steps, taken in any order."
                ),
                needs=("The dataset of simulate.yaml, under paths.data_root.",),
            ),
            "train": Step(
                app="train",
                stage="learned_closure",
                blocks=TRAINING_BLOCKS,
                what=(
                    "Train the closure inside the solver: rollouts of a horizon that "
                    "grows from 1 to 30 steps, with the total variation term."
                ),
                needs=(
                    "weights.G=<run directory of pretrain.yaml>, on the command line.",
                    "The dataset of simulate.yaml, under paths.data_root.",
                ),
            ),
            "eval": Step(
                app="eval",
                stage="learned_closure_eval",
                blocks=("data", "task"),
                what="Roll the trained solver out and score it against the data.",
                needs=(
                    "weights.solver=<run directory of train.yaml>, on the command line. "
                    "The model is the one that run trained.",
                    "The dataset of simulate.yaml, under paths.data_root.",
                ),
                required=("solver",),
            ),
        },
    ),
}

NOTES: dict[str, str] = {
    "group": "The simulation's name, <group>/<id>, names its dataset and its outputs.",
    "features": "What the flow has, which picks the terms of a recipe.",
    "units": "The unit system of the values below.",
    "N_simulations": "How many simulations the case runs.",
    "physics": "The equations and their parameters.",
    "lattice": "The velocity set.",
    "collision": "The collision that relaxes the populations.",
    "equilibrium_closure": "The numeric closure of each population.",
    "discretization": "The grid in space and time.",
    "boundary_conditions": "The faces of the domain.",
    "initial_conditions": "The state at time zero, painted by initialize.py of the group.",
    "solver": "The solver family and its settings.",
    "data": (
        "The datasets the run reads. Each records the simulation that made it, and the "
        "run takes physics, lattice, boundary conditions and grid from there."
    ),
    "model": "The learned closures the run trains or runs (models/<name>.yaml).",
    "task": "What the job does: the loop, the loss, the dataset, or the forecast.",
    "optimizer": "The optimizer of the training.",
    "scheduler": "The learning-rate schedule.",
}


def comment(text: str, *, first: str = "", rest: str = "") -> list[str]:
    """
    Wrap a text as YAML comment lines.

    Args:
        text: The text to wrap.
        first: The indent of the first line, inside the comment.
        rest: The indent of the other lines, inside the comment.

    Returns:
        The lines, each starting with ``# `` and at most ``WIDTH`` characters wide.
    """
    return [
        f"# {line}"
        for line in textwrap.wrap(
            text, WIDTH - 2, initial_indent=first, subsequent_indent=rest
        )
    ]


@cache
def planned(
    experiment: str,
) -> tuple[PipelineConfig, dict[str, GridManifest], dict[str, dict[str, Any]]]:
    """
    Load the pipeline of an experiment and plan its points.

    Args:
        experiment: The paper directory under ``experiments/``.

    Returns:
        The pipeline config, the grid manifest of each stage by stage name, and the
        records of the datasets that the pipeline writes.
    """
    pipeline = load_pipeline(EXPERIMENTS / experiment / "pipeline.yaml")
    written: dict[str, dict[str, Any]] = {}
    return pipeline, plan_pipeline(pipeline, written=written), written


def point_overrides(experiment: str, name: str) -> list[str]:
    """
    List the command-line overrides of the point that an example file writes out.

    The list leaves out the ``paths.run_dir`` that the launcher gives each point.

    Args:
        experiment: The key of ``EXAMPLES``.
        name: The step, a key of its ``steps``.

    Returns:
        The Hydra overrides.

    Raises:
        ValueError: If the example picks no point or more than one point of the stage.
    """
    example = EXAMPLES[experiment]
    step = example.steps[name]
    pipeline, manifests, _ = planned(experiment)
    stage = next(item for item in pipeline.stages if item.name == step.stage)
    points = [
        point
        for point in manifests[step.stage].points
        if all(point.params.get(key) == value for key, value in example.point.items())
    ]
    if len(points) != 1:
        raise ValueError(
            f"{experiment}: {example.point} picks {len(points)} points of stage "
            f"{step.stage!r}, not one"
        )
    (point,) = points
    overrides = TrialRunner(stage).hydra_overrides(
        dict(point.params), trial_id=point.id
    )
    return [item for item in overrides if not item.startswith("paths.run_dir=")]


def presets(overrides: Sequence[str], written: Sequence[str]) -> list[str]:
    """
    List the groups that the point selects, as entries of a ``defaults:`` list.

    Args:
        overrides: The overrides of the point.
        written: The root keys that the file writes out.

    Returns:
        One ``override /<group>: <preset>`` for each group, the simulation as ``null``.
        A block that the file writes out in full needs no entry, unless the preset is
        also what gives it its type.
    """
    chosen = {"sim": "null"}
    for item in rewrite_overrides(overrides):
        key, _, value = item.partition("=")
        if "." in key or "@" in key or key.startswith(("+", "~", "-")):
            continue
        group = key.split("/")[0]
        # ``model`` is null in the base, so the block below states it whole.
        if (Project.current().configs / group).is_dir() and group != "model":
            chosen[group] = value
    return [f"  - override /{group}: {value}" for group, value in chosen.items()]


def example(experiment: str, name: str) -> str:
    """
    Render the text of ``experiments/<experiment>/<name>.yaml``.

    Args:
        experiment: The key of ``EXAMPLES``.
        name: The step, a key of its ``steps``.

    Returns:
        The file text: a header, the presets it selects, then the blocks of the step.

    Raises:
        ValueError: If the run changes what its dataset records, which the file cannot
            state.
    """
    ensure_hydra_env()
    step = EXAMPLES[experiment].steps[name]
    overrides = point_overrides(experiment, name)
    raw = compose_hydra(overrides)
    applied = OmegaConf.create(OmegaConf.to_container(raw))
    assert isinstance(applied, DictConfig)
    with planned_datasets(planned(experiment)[2]):
        finalize_composed_cfg(applied)
    shown = OmegaConf.to_container(raw, resolve=False)
    assert isinstance(shown, dict)
    if "data" in step.blocks:
        # A point can restate what its dataset records. Anything else would be a
        # change of the simulation, which a run that reads data cannot make from a file.
        for key in SIMULATION_KEYS & shown.keys() - {"data_tier", "group", "id"}:
            record = planned(experiment)[2]
            stated = OmegaConf.to_container(OmegaConf.create({key: shown[key]}))
            if not any(_within(stated, r["simulation"]) for r in record.values()):
                raise ValueError(f"{name}: a file cannot change the recorded {key}")
    task = shown["task"]
    # The recipe lists a term for every physics, each with the facts it applies under.
    # The file keeps the ones that apply to this run, as the app does.
    if step.app == "train":
        task["train"]["loss"] = OmegaConf.to_container(applied.task.train.loss)
    if step.app == "eval":
        task["eval"].pop("diagnostics", None)
        forecast = OmegaConf.to_container(applied.task.eval.forecast)
        assert isinstance(forecast, dict)
        task["eval"]["forecast"] = {k: v for k, v in forecast.items() if v is not None}

    point = ", ".join(f"{k}={v}" for k, v in EXAMPLES[experiment].point.items())
    lines = [
        *comment(f"{experiment}, {name}: {step.what}"),
        "#",
        *comment(
            "The blocks below are what this step is about. The rest (machine, paths, "
            "logging) comes from configs/base.yaml, and `--cfg job` prints every value."
        ),
        "#",
        f"#     python -m neurde.apps.{step.app} --config-dir experiments/{experiment} "
        f"--config-name {name} [overrides]",
        *(["#", "# The pipeline also gives the run:"] if step.needs else []),
        *(
            line
            for item in step.needs
            for line in comment(item, first="  - ", rest="    ")
        ),
        "#",
        *comment(
            f"The point ({point}) of the stage `{step.stage}` of pipeline.yaml. "
            "Generated by `python scripts/experiment_examples.py`: a test fails when "
            "it is stale."
        ),
        "",
        "defaults:",
        "  - base",
        *presets(overrides, step.blocks),
        "  - _self_",
    ]
    for key in step.blocks:
        if shown.get(key) in (None, {}, []):
            continue
        block = OmegaConf.to_yaml(OmegaConf.create({key: shown[key]}), resolve=False)
        lines.append("")
        if key in NOTES:
            lines.extend(comment(NOTES[key]))
        lines.extend(block.rstrip().splitlines())
    if step.required:
        lines.extend(["", "# Where the trained weights are: a training run."])
        lines.append("weights:")
        lines.extend(f"  {key}: ???" for key in step.required)
    output = "${data.0}" if "data" in step.blocks else "${group}/${id}"
    lines.extend(
        [
            "",
            "hydra:",
            "  run:",
            f"    dir: outputs/{output}/${{task.name}}/job_"
            "${oc.env:STAMP,${now:%y%m%d_%H%M%S_%f}}",
            "",
        ]
    )
    return "\n".join(lines)


def _within(stated: object, recorded: object) -> bool:
    """Whether every value of *stated* is the value of *recorded* at the same place."""
    if isinstance(stated, dict):
        return isinstance(recorded, dict) and all(
            key in recorded and _within(value, recorded[key])
            for key, value in stated.items()
        )
    return stated == recorded


def main(argv: Sequence[str] | None = None) -> int:
    """
    Write the example files of each paper, or with ``--check`` list the stale ones.

    Args:
        argv: The command-line arguments. None reads ``sys.argv``.

    Returns:
        The exit status: 1 when ``--check`` finds a missing or stale file, 0 otherwise.
    """
    parser = argparse.ArgumentParser(
        description="Write (or check) the example configs in experiments/."
    )
    parser.add_argument("experiments", nargs="*", help="default: every paper")
    parser.add_argument("--check", action="store_true", help="fail if one is stale")
    args = parser.parse_args(argv)

    stale = []
    for experiment in args.experiments or sorted(EXAMPLES):
        for name in EXAMPLES[experiment].steps:
            path = EXPERIMENTS / experiment / f"{name}.yaml"
            text = example(experiment, name)
            if args.check:
                if not path.is_file() or path.read_text() != text:
                    stale.append(str(path.relative_to(ROOT)))
            else:
                path.write_text(text)
                size = len(text.splitlines())
                print(f"wrote {path.relative_to(ROOT)} ({size} lines)")
    if stale:
        print(
            "stale (run `python scripts/experiment_examples.py`):", *stale, sep="\n  "
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
