# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.campaigns.scaling.campaign_continue`: which run a continued campaign resumes,
and the overrides it resumes with, decided from the trees a training run left behind."""

from __future__ import annotations

from pathlib import Path

from neurde.campaigns.scaling.campaign_continue import (
    apply_resume_overrides,
    decide_cooldown_continue,
    decide_seed_continue,
    find_best_hydra_run,
)
from tests.support.campaigns import (
    cooldown_entry,
    hydra_run_dir,
    seed_entry,
    touch_checkpoint,
)


def test_find_best_hydra_run_picks_highest_step(tmp_path: Path) -> None:
    root = tmp_path / "w128" / "seed"
    hydra_a = hydra_run_dir(root, "job_a")
    hydra_b = hydra_run_dir(root, "job_b")
    touch_checkpoint(hydra_a / "checkpoints" / "train", 100)
    touch_checkpoint(hydra_b / "checkpoints" / "train", 5000)
    found, step = find_best_hydra_run(root)
    assert found == hydra_b
    assert step == 5000


def test_apply_resume_overrides_omits_boolean_from_checkpoint(tmp_path: Path) -> None:
    hydra = hydra_run_dir(tmp_path / "run")
    overrides = apply_resume_overrides(
        ["task.train.from_checkpoint=true", "task.train.loop.max_steps=5000"],
        hydra_run_dir=hydra,
    )
    assert not any(o == "task.train.from_checkpoint=true" for o in overrides)
    assert not any(o.startswith("task.train.from_checkpoint=") for o in overrides)
    resume = hydra.resolve().as_posix()
    assert f"paths.resume_from={resume}" in overrides
    assert not any(o.startswith("hydra.run.dir=") for o in overrides)


def test_apply_resume_overrides_strips_prior_hydra_run_dir(tmp_path: Path) -> None:
    hydra = hydra_run_dir(tmp_path / "run")
    overrides = apply_resume_overrides(
        [
            "task.train.loop.max_steps=5000",
            "hydra.run.dir=outputs/scaling/w64/seed/hydra/job_fresh",
        ],
        hydra_run_dir=hydra,
    )
    resume = hydra.resolve().as_posix()
    assert f"paths.resume_from={resume}" in overrides
    assert not any(o.startswith("hydra.run.dir=") for o in overrides)
    assert not any("job_fresh" in o for o in overrides)


def test_seed_continue_resume_and_complete(tmp_path: Path) -> None:
    root = tmp_path / "w64" / "seed"
    hydra = hydra_run_dir(root)
    touch_checkpoint(hydra / "checkpoints" / "train", 1200)
    entry = seed_entry(
        paths_run_dir=str(root),
        hydra_overrides=["task.train.loop.max_steps=5000"],
    )
    decision, overrides = decide_seed_continue(entry, skip_complete=True)
    assert decision.status == "resume"
    assert decision.global_step == 1200
    assert any(o.startswith("paths.resume_from=") for o in overrides)
    resume = hydra.resolve().as_posix()
    assert f"paths.resume_from={resume}" in overrides
    assert not any(o.startswith("hydra.run.dir=") for o in overrides)

    touch_checkpoint(hydra / "checkpoints" / "train", 6000, kind="milestone")
    done, _ = decide_seed_continue(entry, skip_complete=True)
    assert done.status == "complete"


def test_cooldown_continue_from_seed_milestone(tmp_path: Path) -> None:
    seed_root = tmp_path / "w128" / "seed"
    seed_hydra = hydra_run_dir(seed_root)
    touch_checkpoint(seed_hydra / "checkpoints" / "train", 5904, kind="milestone")

    cool_root = tmp_path / "w128" / "cooldown" / "b1e16"
    entry = cooldown_entry(
        cooldown_id="w128_b1e16",
        paths_run_dir=str(cool_root),
        seed_paths_run_dir=str(seed_root),
        resume_milestone_step=5904,
        hydra_overrides=[
            "task.train.loop.max_steps=6946",
            "scheduler.cooldown_from_step=5904",
        ],
    )
    decision, overrides = decide_cooldown_continue(entry, skip_complete=True)
    assert decision.status == "fresh"
    assert decision.from_checkpoint is not None
    assert "5904" in decision.from_checkpoint.name
    assert any("task.train.from_checkpoint=" in o for o in overrides)
    assert not any(o.startswith("paths.resume_from=") for o in overrides)
    assert any(o == "task.train.resume_scheduler=false" for o in overrides)
    assert any(o == "task.train.resume_tracker=false" for o in overrides)


def test_cooldown_resume_partial(tmp_path: Path) -> None:
    cool_root = tmp_path / "w128" / "cooldown" / "b1e16"
    hydra = hydra_run_dir(cool_root)
    touch_checkpoint(hydra / "checkpoints" / "train", 6000)
    entry = cooldown_entry(
        cooldown_id="w128_b1e16",
        paths_run_dir=str(cool_root),
        seed_paths_run_dir=str(tmp_path / "w128" / "seed"),
        resume_milestone_step=5904,
        hydra_overrides=["task.train.loop.max_steps=6946"],
    )
    decision, overrides = decide_cooldown_continue(entry, skip_complete=True)
    assert decision.status == "resume"
    assert any(o.startswith("paths.resume_from=") for o in overrides)
