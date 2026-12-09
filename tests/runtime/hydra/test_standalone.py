# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/runtime/hydra/standalone.py`: what the config-dir-rooted apps share."""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import initialize_config_dir
from neurde.runtime.hydra.standalone import compose_in_dir
from tests.support.standalone import (
    compose_periodic_flow_analyze_config,
    compose_rollout_viz_config,
)


def _config_dir(root: Path, name: str, value: int) -> Path:
    directory = root / name
    directory.mkdir()
    (directory / "config.yaml").write_text(f"answer: {value}\nother: 0\n")
    return directory


def test_compose_in_dir_composes_the_config_of_that_directory(tmp_path: Path) -> None:
    directory = _config_dir(tmp_path, "mine", 7)

    cfg = compose_in_dir(directory, ["other=3"])

    assert (cfg.answer, cfg.other) == (7, 3)


def test_compose_in_dir_joins_a_hydra_session_that_is_already_open(
    tmp_path: Path,
) -> None:
    """Under `@hydra.main` a second `initialize_config_dir` raises, so the open session
    is the one composed from."""
    opened = _config_dir(tmp_path, "opened", 1)
    asked_for = _config_dir(tmp_path, "asked_for", 2)

    with initialize_config_dir(config_dir=str(opened), version_base="1.3"):
        cfg = compose_in_dir(asked_for, [])

    assert cfg.answer == 1


def test_a_standalone_run_with_no_run_dir_runs_where_it_was_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    run_cfg = compose_rollout_viz_config([f"task.input_file={tmp_path / 'r.h5'}"])

    assert run_cfg.paths.run_dir is not None
    assert Path(run_cfg.paths.run_dir) == tmp_path


def test_a_standalone_config_with_no_paths_block_gets_none(tmp_path: Path) -> None:
    run_cfg = compose_periodic_flow_analyze_config(
        [f"task.input_file={tmp_path / 'r.h5'}"]
    )

    assert not hasattr(run_cfg, "paths")
