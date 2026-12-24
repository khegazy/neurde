# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/io/dataset/manifest.py`: ``manifest.yaml`` of a simulation's tier slots."""

from __future__ import annotations

from pathlib import Path

import pytest
from neurde.io.dataset.layout import SIMULATION_CHECKPOINT_DIR
from neurde.io.dataset.manifest import (
    load_manifest,
    manifest_resolve_relative,
    publish_slot,
    simulation_complete,
    tier_complete,
)
from pydantic import ValidationError


@pytest.mark.parametrize("tier", ["64", "full"])
def test_a_published_tier_is_resolved_from_the_manifest(
    tmp_path: Path, tier: str
) -> None:
    sim = tmp_path / "sim"
    sim.mkdir()
    publish_slot(sim, tier, simulation_name="acoustic/mvp", identity_key="abc123")
    manifest = load_manifest(sim)
    assert manifest is not None
    assert manifest.simulation_name == "acoustic/mvp"
    assert manifest.identity_key == "abc123"
    assert manifest_resolve_relative(sim, data_tier=tier) == f"tiers/{tier}/rollout.h5"


def test_the_manifest_resolves_by_spatial_shape_when_no_data_tier_is_set(
    tmp_path: Path,
) -> None:
    sim = tmp_path / "sim"
    sim.mkdir()
    publish_slot(sim, "256")
    publish_slot(sim, "full")
    rel = manifest_resolve_relative(sim, spatial_resolution=[256, 256])
    assert rel == "tiers/256/rollout.h5"


def test_publishing_a_slot_keeps_the_other_slots_and_what_was_recorded_before(
    tmp_path: Path,
) -> None:
    sim = tmp_path / "sim"
    sim.mkdir()
    publish_slot(sim, "full", simulation_name="acoustic/mvp", identity_key="abc123")
    publish_slot(sim, "64")
    publish_slot(sim, "128", relative_path="tiers/128/other.h5")

    manifest = load_manifest(sim)

    assert manifest is not None
    assert (manifest.simulation_name, manifest.identity_key) == (
        "acoustic/mvp",
        "abc123",
    )
    assert manifest.relative_path("full") == "tiers/full/rollout.h5"
    assert manifest.relative_path("64") == "tiers/64/rollout.h5"
    assert manifest.relative_path("128") == "tiers/128/other.h5"
    assert manifest.relative_path("256") is None


def test_a_manifest_with_a_key_it_does_not_define_is_refused(tmp_path: Path) -> None:
    sim = tmp_path / "sim"
    sim.mkdir()
    (sim / "manifest.yaml").write_text("version: 1\nactive: {}\nsurprise: 1\n")

    with pytest.raises(ValidationError, match="surprise"):
        load_manifest(sim)


def _published(sim: Path) -> Path:
    sim.mkdir()
    publish_slot(sim, "full")
    rollout = sim / "tiers" / "full" / "rollout.h5"
    rollout.parent.mkdir(parents=True)
    rollout.touch()
    return rollout


def test_a_simulation_is_complete_when_its_rollout_is_published_and_nothing_resumes(
    tmp_path: Path,
) -> None:
    sim = tmp_path / "sim"
    assert not simulation_complete(sim)

    _published(sim)
    (sim / SIMULATION_CHECKPOINT_DIR).mkdir()

    assert simulation_complete(sim)


def test_a_simulation_with_a_checkpoint_left_is_not_complete(tmp_path: Path) -> None:
    sim = tmp_path / "sim"
    _published(sim)
    checkpoint = sim / SIMULATION_CHECKPOINT_DIR / "rank0-step5.pt"
    checkpoint.parent.mkdir()
    checkpoint.touch()

    assert not simulation_complete(sim)


def test_a_published_rollout_that_is_gone_is_not_complete(tmp_path: Path) -> None:
    sim = tmp_path / "sim"
    _published(sim).unlink()

    assert not simulation_complete(sim)


def test_a_rollout_nobody_published_is_not_complete(tmp_path: Path) -> None:
    sim = tmp_path / "sim"
    sim.mkdir()
    (sim / "tiers" / "full").mkdir(parents=True)
    (sim / "tiers" / "full" / "rollout.h5").touch()

    assert not simulation_complete(sim)


def test_a_manifest_that_published_another_tier_does_not_complete_the_full_one(
    tmp_path: Path,
) -> None:
    sim = tmp_path / "sim"
    sim.mkdir()
    publish_slot(sim, "64")
    (sim / "tiers" / "64").mkdir(parents=True)
    (sim / "tiers" / "64" / "rollout.h5").touch()

    assert not simulation_complete(sim)


def test_a_tier_is_complete_when_its_rollout_is_published_and_there(
    tmp_path: Path,
) -> None:
    sim = tmp_path / "sim"
    assert not tier_complete(sim, "64")

    publish_slot(sim, "64")
    assert not tier_complete(sim, "64")

    rollout = sim / "tiers" / "64" / "rollout.h5"
    rollout.parent.mkdir(parents=True)
    rollout.touch()
    assert tier_complete(sim, "64")
    assert not tier_complete(sim, "32")
    assert not tier_complete(sim, "full")
