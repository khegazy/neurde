# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Campaign trees and specs for the tests of `neurde.campaigns`.

A campaign works on directories a training run leaves behind (``hydra/<job>/.hydra``,
``checkpoints/train/_save-<kind>_step-<n>.pt``) and on a typed `CampaignSpec`; the
builders here make exactly those, so a test states what it needs of them and no more.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from neurde.campaigns.scaling.analysis.plots.prepared import IsoflopCurve, IsoflopPoint
from neurde.campaigns.scaling.campaign_schema import (
    CampaignSpec,
    LauncherConfig,
    ReferenceConfig,
    TrainingConfig,
)
from neurde.campaigns.scaling.capacity import LearnedClosureCapacity
from neurde.campaigns.scaling.learned_closure_capacity import (
    ScalePoint,
    hydra_overrides_for_point,
)
from neurde.campaigns.scaling.manifest import (
    CampaignManifest,
    CooldownPointEntry,
    SeedRunEntry,
)


def touch_checkpoint(train_dir: Path, step: int, kind: str = "latest") -> Path:
    """
    An (empty) training checkpoint file of *kind* (``latest`` / ``milestone``) at
    *step*.

    The campaign tooling only reads the name, so the file has no payload. *train_dir*
    is the run's ``checkpoints/train`` directory; it is created.
    """
    train_dir.mkdir(parents=True, exist_ok=True)
    path = train_dir / f"_save-{kind}_step-{step}.pt"
    path.write_bytes(b"")
    return path


def hydra_run_dir(run_root: Path, job: str = "job_1") -> Path:
    """The Hydra job directory ``<run_root>/hydra/<job>`` a training run leaves, with
    its ``.hydra/config.yaml``; returned so a test can put checkpoints under it."""
    hydra = run_root / "hydra" / job
    hydra.mkdir(parents=True)
    (hydra / ".hydra").mkdir()
    (hydra / ".hydra" / "config.yaml").write_text("paths: {}\n")
    return hydra


def minimal_campaign(
    *,
    compute: Mapping[str, object] | None = None,
    training: Mapping[str, object] | None = None,
    axes: Mapping[str, Sequence[int]] | None = None,
    reference: Mapping[str, object] | None = None,
    launcher: Mapping[str, object] | None = None,
) -> CampaignSpec:
    """
    A small learned closure scaling campaign: two budgets (1e18, 3e18), widths 32 and 128.

    Each section given replaces the default one wholesale, as in the campaign YAML.
    """
    fields: dict[str, object] = {
        "name": "test",
        "compute": compute or {"flop_budgets": [1e18, 3e18]},
        "training": training
        or {"global_batch_size": 32, "spatial_shape": [100, 80], "warmup_steps": 100},
        "axes": axes or {"width": [32, 128]},
    }
    if reference is not None:
        fields["reference"] = reference
    if launcher is not None:
        fields["launcher"] = launcher
    return CampaignSpec.model_validate(fields)


def seed_entry(**fields: Any) -> SeedRunEntry:
    """A manifest seed run for width 64 (``w64``); *fields* replace any of its
    columns."""
    defaults: dict[str, Any] = {
        "seed_id": "w64",
        "width": 64,
        "coeff_width": 64,
        "basis_width": 64,
        "rank": 32,
        "flops_per_step": 1,
        "n_parameters": 1000,
        "coeff_forward_fraction": None,
        "basis_forward_fraction": None,
        "max_steps": 100,
        "milestone_steps": [],
        "paths_run_dir": "outputs/scaling/w64/seed",
        "hydra_overrides": [],
        "capacity": LearnedClosureCapacity(
            coeff_layers=[4, 64, 1], basis_layers=[4, 64, 1], rank=32
        ),
    }
    return SeedRunEntry(**{**defaults, **fields})


def cooldown_entry(**fields: Any) -> CooldownPointEntry:
    """A manifest cooldown point of seed ``w128`` at budget ``b1e15``; *fields* replace
    any column."""
    defaults: dict[str, Any] = {
        "cooldown_id": "w128_b1e15",
        "seed_id": "w128",
        "width": 128,
        "coeff_width": 128,
        "basis_width": 128,
        "rank": 64,
        "flop_budget": 1e15,
        "budget_label": "b1e15",
        "cooldown_from_step": 100,
        "cooldown_to_step": 246,
        "cooldown_span_steps": 146,
        "flops_per_step": 1,
        "flops_projected_total": 1,
        "resume_milestone_step": 100,
        "paths_run_dir": "outputs/scaling/w128/cooldown/b1e15",
        "seed_paths_run_dir": "outputs/scaling/w128/seed",
        "hydra_overrides": [],
        "capacity": LearnedClosureCapacity(
            coeff_layers=[4, 128, 1], basis_layers=[4, 128, 1], rank=64
        ),
    }
    return CooldownPointEntry(**{**defaults, **fields})


def campaign_manifest(**fields: Any) -> CampaignManifest:
    """An empty learned closure campaign manifest; *fields* replace any of its columns."""
    defaults: dict[str, Any] = {
        "campaign": "test_campaign",
        "family": "learned_closure_mlp",
        "case": "flow_around_objects/cylinder",
        "model": "learned_closure_mlp_g",
        "task": "train_closure",
        "population": "G",
        "flop_budgets": [1e15],
        "launcher": LauncherConfig(),
        "reference": ReferenceConfig(),
        "training": TrainingConfig(spatial_shape=[100, 80]),
    }
    return CampaignManifest(**{**defaults, **fields})


def sample_rows(
    shape: Literal["parabola", "power_law"] = "parabola",
) -> list[dict[str, str]]:
    """
    Cooldown rows of an iso-FLOP analysis (CSV-style strings), two budgets by three
    widths.

    ``parabola``: widths 64 / 128 / 256 with the loss a parabola about width 128 (an
    interior minimum a fit can find). ``power_law``: widths 96 / 128 / 160 with loss
    falling as 1 / width (a monotone curve). Every row is ``status="ok"`` and within
    the FLOP band.
    """
    widths = [64, 128, 256] if shape == "parabola" else [96, 128, 160]
    rows: list[dict[str, str]] = []
    for budget_label, budget in (("b1e14", 1e14), ("b1e15", 1e15)):
        for width in widths:
            if shape == "parabola":
                loss = 1e-4 * ((width - 128.0) / 128.0) ** 2 + 1e-6
                flops = budget * 0.9999
            else:
                loss = 1e-3 / width
                flops = budget * (1.0 - 1e-4)
            rows.append(
                {
                    "cooldown_id": f"w{width}_{budget_label}",
                    "width": str(width),
                    "budget_label": budget_label,
                    "flop_budget": str(budget),
                    "n_parameters_planned": str(50_000 * width),
                    "global_step": str(int(budget // 1e12)),
                    "valid_loss": str(loss),
                    "cumulative_flops": str(flops),
                    "flop_rel_error": "-0.0001",
                    "status": "ok",
                }
            )
    return rows


def width_parabola_curve() -> IsoflopCurve:
    """
    An iso-FLOP curve with a parabolic loss about the width 200, in log10 of the width.

    The parameter count grows as the square of the width, so the width and the count
    axes give different vertices.
    """
    points = tuple(
        IsoflopPoint(
            cooldown_id=f"w{width}_b1e14",
            width=width,
            budget_label="b1e14",
            flop_budget=1e14,
            n_parameters=1000 * width**2,
            global_step=100,
            loss=1.0 + (math.log10(width) - math.log10(200.0)) ** 2,
            cumulative_flops=1e14,
            flop_rel_error=-1e-4,
        )
        for width in [50, 100, 200, 400, 800]
    )
    return IsoflopCurve(budget_label="b1e14", flop_budget=1e14, points=points)


def _with_records(overrides: Sequence[str]) -> list[str]:
    """*overrides* with the dataset that their ``data=[...]`` names recorded."""
    from tests.support.cases import training_data

    items = list(overrides)
    for item in overrides:
        if item.startswith("data=["):
            items.remove(item)
            items[:0] = training_data(item[len("data=[") : -1], items)
    return items


def production_like_argv(
    point: ScalePoint, *, resume_from: str | None = None
) -> list[str]:
    """
    The argv of a scaling campaign's training job for *point*, as Slurm starts it.

    ``python -m neurde.apps.train ...`` with the point's Hydra overrides, the tracker
    group, a concrete ``hydra.run.dir`` (a nested ``${}`` is illegal as a CLI override),
    distributed-Slurm flags and, with *resume_from*, ``paths.resume_from``; case-level
    overrides are normalised the way the app does.
    """
    from neurde.apps._launch import normalize_case_cli_overrides

    run_dir = f"outputs/scaling/cylinder_learned_closure_G/{point.run_suffix}"
    overrides = hydra_overrides_for_point(
        point,
        run_dir=run_dir,
        extra=[
            "launch.tracker.group=cylinder_learned_closure_G_scaling",
            f"launch.tracker.run_name=cylinder_learned_closure_G_{point.run_suffix}",
            f"hydra.run.dir={run_dir}/hydra/job_test",
            "distributed.is_distributed=true",
            "distributed.is_slurm=true",
        ],
    )
    if resume_from is not None:
        overrides.append(f"paths.resume_from={resume_from}")
    argv = ["neurde.apps.train", *_with_records(overrides)]
    normalize_case_cli_overrides(argv)
    return argv


def write_resume_run_dir(root: Path, overrides: Sequence[str]) -> Path:
    """
    A run directory *root* holding the resolved config of a run launched with
    *overrides*: what ``paths.resume_from`` points at.

    Returns *root*.
    """
    from neurde.config.plain import to_plain_value
    from neurde.runtime.hydra.compose import compose_run_config
    from neurde.runtime.resume import store_resolved_config

    items = _with_records(overrides)
    store_resolved_config(root, to_plain_value(compose_run_config(items)))
    return root
