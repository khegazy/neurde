# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Write the flat ``experiments/<paper>/train.yaml`` of each paper.

The file holds one representative training run of the paper, flat. A run is composed
from a case, a model, a recipe and a handful of presets, so reading one means opening
them all. The ``train.yaml`` of a paper has every value of one of its runs written out.
It is what ``--cfg job`` prints, with a note on where each block comes from. It is a
Hydra config in its own right::

    python -m neurde.apps.train --config-dir experiments/<paper> --config-name train [overrides]

The run is a point of a stage of the paper's ``pipeline.yaml`` (:data:`RUNS`). The file
composes to the run that this point composes to, which ``tests/experiments`` checks. So
the file cannot drift from the pipeline. After a change to a preset, a recipe or the
pipeline, run::

    python scripts/flat_run.py            # rewrite every train.yaml
    python scripts/flat_run.py --check    # fail if one is stale

The generator is a script because it writes the files of the repository's papers and no
module of the package calls it. ``tests/experiments/test_flat_runs.py`` imports it to
compare its output with the files. The prettier hook of ``.pre-commit-config.yaml``
skips the generated files.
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

import yaml
from neurde.campaigns.common.launchers import TrialRunner
from neurde.campaigns.grid.manifest import GridManifest
from neurde.campaigns.grid.plan import plan_pipeline
from neurde.campaigns.grid.schema import PipelineConfig, load_pipeline
from neurde.config.project import Project
from neurde.config.simulation_models import SIMULATION_KEYS
from neurde.runtime.hydra.compose import (
    compose_hydra,
    finalize_composed_cfg,
)
from neurde.runtime.hydra.paths import ensure_hydra_env
from neurde.runtime.hydra.recorded_case import NO_CASE_FILE, planned_datasets
from omegaconf import DictConfig, OmegaConf, open_dict

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
WIDTH = 92


@dataclass(frozen=True)
class FlatRun:
    """
    The run of a paper that its ``train.yaml`` writes out.

    Args:
        stage: The pipeline stage that the run is a point of.
        point: The parameters that pick the point. A subset that matches exactly one
            point.
        what: What the run is, in one or two sentences.
        needs: What the pipeline gives the run at launch, such as weights and data, that
            the file does not carry.
    """

    stage: str
    point: dict[str, object]
    what: str
    needs: tuple[str, ...]


RUNS: dict[str, FlatRun] = {
    "neural_equilibria": FlatRun(
        stage="learned_closure",
        point={"sim": "sod/subsonic"},
        what=(
            "The closure of G inside the solver on the subsonic Sod shock tube: rollouts "
            "of a horizon that grows from 1 to 30 steps, with the total variation term, "
            "from the closure the static pretraining trained."
        ),
        needs=(
            "weights.G: the run directory of the `pretrain` stage on the same case.",
            "The dataset of the `data` stage, under paths.data_root.",
        ),
    ),
}

NOTES: dict[str, str] = {
    "task": (
        "The job and its recipe: configs/task/<task>.yaml and the recipe "
        "configs/task/<task>/<recipe>.yaml (the loop, the loss, the dataset and the "
        "diagnostics of the run), then what the experiment sets on top."
    ),
    "model": "models/<name>.yaml: the learned closures and collision the run trains.",
    "data": (
        "The datasets the run reads, as <group>/<case>. Each records the case that "
        "simulated it (config.yaml), and the run takes physics, lattice, boundary "
        "conditions and grid from there."
    ),
    "domain_decomposition": "configs/domain_decomposition/: how ranks split the grid (off).",
    "distributed": "configs/distributed/: the process group (a single process).",
    "io": "configs/io/<preset>.yaml: how rollouts and forecasts are written to disk.",
    "launch": (
        "configs/launch/<preset>.yaml: the machine (device, seed, data workers, tracker). "
        "Change launch.device for another machine."
    ),
    "precision": (
        "The floating-point precision of the run (config.yaml): the physics' dtype, and "
        "mixed precision for the learned forwards."
    ),
    "plots": "configs/plots/<preset>.yaml: the figures a run draws.",
    "optimizer": (
        "configs/optimizer/<preset>.yaml. Kept at the root so optimizer.lr overrides "
        "directly; it is the optimizer of task.train."
    ),
    "scheduler": "configs/scheduler/<preset>.yaml: the learning-rate schedule, as above.",
    "gradient_clipping": "configs/gradient_clipping/<preset>.yaml: as above.",
    "data_tier": (
        "null reads the dataset at full resolution; an integer reads that coarse-grained "
        "tier of it."
    ),
    "plugins": (
        "Modules a project imports to register what it adds to neurde (config.yaml); none "
        "here."
    ),
    "check_yes": "An option of neurde.apps.check (the pre-flight); a training run ignores it.",
    "check_synthetic": "An option of neurde.apps.check; a training run ignores it.",
    "runtime_logging": "How often the run logs and validates (every_n steps).",
    "runtime_control": "Tracks and bindings that drive a run from its clock; none here.",
    "paths": (
        "Where the run reads and writes: data_root holds the datasets; run_dir names the "
        "output directory (null: the one under hydra.run.dir)."
    ),
}

LOSS_NOTE = (
    "The loss terms that apply to this run, each keyed by its metric. The recipe "
    "(configs/task/<task>/<recipe>.yaml) lists a term for every physics and flow, each "
    "with the facts it applies under (when / any / unless); the app keeps the ones the "
    "case and the model meet, and this file has only those."
)

HYDRA_NOTE = (
    "Where Hydra writes the run: outputs/<first dataset>/<task>/job_<stamp>, as under "
    "configs/config.yaml."
)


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


def point_overrides(experiment: str) -> list[str]:
    """
    List the command-line overrides of the run's point of the pipeline.

    The list leaves out the ``paths.run_dir`` that the launcher gives each point.

    Args:
        experiment: The key of ``RUNS``.

    Returns:
        The Hydra overrides.

    Raises:
        ValueError: If the point of the run picks no point or more than one point of its
            stage.
    """
    run = RUNS[experiment]
    pipeline, manifests, _ = planned(experiment)
    stage = next(item for item in pipeline.stages if item.name == run.stage)
    points = [
        point
        for point in manifests[run.stage].points
        if all(point.params.get(key) == value for key, value in run.point.items())
    ]
    if len(points) != 1:
        raise ValueError(
            f"{experiment}: {run.point} picks {len(points)} points of stage "
            f"{run.stage!r}, not one"
        )
    (point,) = points
    overrides = TrialRunner(stage).hydra_overrides(
        dict(point.params), trial_id=point.id
    )
    return [item for item in overrides if not item.startswith("paths.run_dir=")]


def drop_case_block(cfg: DictConfig) -> None:
    """
    Take the ``case`` block out of a composed training run.

    The run reads its case from its datasets. What compose still holds under ``case``
    is bookkeeping (the outputs' group and id) and the root blocks that an override
    wrote there.

    Args:
        cfg: The composed root config, which the function updates in place.

    Raises:
        ValueError: If the run changes the recorded case, which the file cannot hold.
    """
    changes = sorted(SIMULATION_KEYS & set(cfg) - {"group", "id", "data_tier"})
    if changes or cfg.get(NO_CASE_FILE):
        raise ValueError(f"a flat run cannot change its recorded case: {changes}")
    with open_dict(cfg):
        # A training run rolls no forecast out.
        for key in ("group", "id", "forecast", NO_CASE_FILE):
            cfg.pop(key, None)


def flat_run(experiment: str) -> str:
    """
    Render the text of ``experiments/<experiment>/train.yaml``.

    The text opens with comments, then holds the composed run. A comment from ``NOTES``
    heads each root key. The loss block has only the terms that apply to the run, as the
    app keeps them. The text ends with the ``hydra.run.dir`` of ``configs/config.yaml``.

    Args:
        experiment: The key of ``RUNS``.

    Returns:
        The file text.

    Raises:
        KeyError: If the composed run has a root key that ``NOTES`` does not describe.
    """
    ensure_hydra_env()
    run = RUNS[experiment]
    overrides = point_overrides(experiment)
    raw = compose_hydra(overrides)
    # The recipe lists a loss term for every physics, each with the facts it applies
    # under; the file keeps the ones that apply to this run, as the app does.
    applied = OmegaConf.create(OmegaConf.to_container(raw))
    assert isinstance(applied, DictConfig)
    with planned_datasets(planned(experiment)[2]):
        finalize_composed_cfg(applied)
    with open_dict(raw):
        raw.task.train.loss = applied.task.train.loss
        drop_case_block(raw)
    run_dir = yaml.safe_load((Project.current().configs / "config.yaml").read_text())[
        "hydra"
    ]["run"]["dir"].replace("${group}/${id}", "${data.0}")

    chosen = ", ".join(f"{key}={value}" for key, value in run.point.items())
    lines = [
        *comment(f"{experiment}: one representative training run, flat."),
        "#",
        *comment(
            f"{run.what} It is the point ({chosen}) of the stage `{run.stage}` of "
            f"experiments/{experiment}/pipeline.yaml."
        ),
        "#",
        *comment(
            "Every value of the run is written out: composed from presets by the usual "
            "app, it is this file. Run it with"
        ),
        "#",
        f"#     python -m neurde.apps.train --config-dir experiments/{experiment} "
        "--config-name train [overrides]",
        "#",
        *comment(
            "Overrides on the command line go on top, in the usual spelling "
            "(optimizer.lr=1e-4, launch.device=cpu, paths.data_root=...)."
        ),
        "#",
        *comment(
            "The pipeline gives the run what this file does not carry; set it on the "
            "command line:"
        ),
        *(
            line
            for item in run.needs
            for line in comment(item, first="  - ", rest="    ")
        ),
        "#",
        *comment(
            "Generated by `python scripts/flat_run.py`: a test fails when it is stale."
        ),
        "",
    ]

    seen = set()
    for line in OmegaConf.to_yaml(raw, resolve=False).splitlines():
        key = line.split(":", 1)[0] if line[:1].isalpha() or line[:1] == "_" else None
        if key is not None and line.startswith(f"{key}:"):
            if key not in NOTES:
                raise KeyError(f"flat_run.NOTES has no note for the root key {key!r}")
            if seen:
                lines.append("")
            lines.extend(comment(NOTES[key]))
            seen.add(key)
        if line == "    loss:":
            lines.extend(f"    {item}" for item in comment(LOSS_NOTE))
        lines.append(line)
    lines.append("")
    lines.extend(comment(HYDRA_NOTE))
    lines.extend(["hydra:", "  run:", f"    dir: {run_dir}", ""])
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """
    Write the ``train.yaml`` of each paper, or with ``--check`` list the stale ones.

    Args:
        argv: The command-line arguments. None reads ``sys.argv``.

    Returns:
        The exit status: 1 when ``--check`` finds a missing or stale file, 0 otherwise.
    """
    parser = argparse.ArgumentParser(
        description="Write (or check) the train.yaml of each paper in experiments/."
    )
    parser.add_argument("experiments", nargs="*", help="default: every paper")
    parser.add_argument("--check", action="store_true", help="fail if one is stale")
    args = parser.parse_args(argv)

    stale = []
    for experiment in args.experiments or sorted(RUNS):
        path = EXPERIMENTS / experiment / "train.yaml"
        text = flat_run(experiment)
        if args.check:
            if not path.is_file() or path.read_text() != text:
                stale.append(str(path.relative_to(ROOT)))
        else:
            path.write_text(text)
            print(f"wrote {path.relative_to(ROOT)} ({len(text.splitlines())} lines)")
    if stale:
        print("stale (run `python scripts/flat_run.py`):", *stale, sep="\n  ")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
