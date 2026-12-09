# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A ``drive:`` block on an obstacle is the runtime-control binding, written where the
obstacle is.

It compiles to the same tracks and bindings a hand-written `runtime_control:`
block would, so there is one driver mechanism and two spellings.
See ``docs/utils/runtime-control.qmd``.
"""

from __future__ import annotations

import pytest
from neurde.config.components.drivers import (
    collect_obstacle_drivers,
    collect_source_drivers,
)
from neurde.config.components.runtime_control import (
    BindingConfig,
    RuntimeControlConfig,
    TrackConfig,
)
from tests.support.assertions import present

RAMP = {
    "type": "linear",
    "time": "accepted_step",
    "t0": 0,
    "t1": 400,
    "y0": 12.0,
    "y1": 20.0,
}


def _obstacle(**extra):
    return {"kind": "Cylinder", "control_id": "body", "radius": 12, **extra}


def test_an_inline_track_becomes_a_track_and_a_binding() -> None:
    control = collect_obstacle_drivers([_obstacle(drive={"radius": RAMP})], None)
    assert control is not None
    assert list(control.tracks) == ["body.radius"]
    assert control.tracks["body.radius"] == TrackConfig.model_validate(RAMP)
    assert [(b.track, b.target) for b in control.bindings] == [
        ("body.radius", "geometry.body.params.radius")
    ]


def test_it_matches_the_hand_written_block() -> None:
    """The spelling differs; what the engine is handed does not."""
    written = RuntimeControlConfig(
        tracks={"body.radius": TrackConfig.model_validate(RAMP)},
        bindings=[
            BindingConfig(track="body.radius", target="geometry.body.params.radius")
        ],
    )
    collected = collect_obstacle_drivers([_obstacle(drive={"radius": RAMP})], None)
    assert collected is not None
    assert collected.tracks == written.tracks
    assert collected.bindings == written.bindings


def test_a_named_track_is_referenced_not_copied() -> None:
    declared = RuntimeControlConfig(tracks={"slow": TrackConfig.model_validate(RAMP)})
    control = collect_obstacle_drivers(
        [_obstacle(drive={"radius": {"track": "slow"}})], declared
    )
    assert control is not None
    assert list(control.tracks) == ["slow"]
    assert [(b.track, b.target) for b in control.bindings] == [
        ("slow", "geometry.body.params.radius")
    ]


def test_pose_and_geometry_go_to_different_target_families() -> None:
    control = collect_obstacle_drivers(
        [_obstacle(drive={"center.x": RAMP, "radius": RAMP})], None
    )
    assert control is not None
    assert sorted(b.target for b in control.bindings) == [
        "geometry.body.params.radius",
        "obstacles.body.pose.center.x",
    ]


def test_an_obstacle_without_a_control_id_is_refused() -> None:
    """A binding names the obstacle it moves, so an unnamed obstacle cannot be
    driven."""
    obstacle = {"kind": "Cylinder", "radius": 12, "drive": {"radius": RAMP}}
    with pytest.raises(ValueError, match="control_id"):
        collect_obstacle_drivers([obstacle], None)


def test_an_undrivable_name_is_refused() -> None:
    with pytest.raises(ValueError, match="cannot drive"):
        collect_obstacle_drivers([_obstacle(drive={"temperature": RAMP})], None)


def test_a_generated_name_may_not_shadow_a_declared_track() -> None:
    declared = RuntimeControlConfig(
        tracks={"body.radius": TrackConfig.model_validate(RAMP)}
    )
    with pytest.raises(ValueError, match="already declared"):
        collect_obstacle_drivers([_obstacle(drive={"radius": RAMP})], declared)


def test_obstacles_without_drive_leave_the_block_alone() -> None:
    assert collect_obstacle_drivers([_obstacle()], None) is None
    declared = RuntimeControlConfig(tracks={"slow": TrackConfig.model_validate(RAMP)})
    assert collect_obstacle_drivers([_obstacle()], declared) is declared


def test_folding_the_same_obstacles_twice_is_folding_them_once() -> None:
    """
    A run validates again when a dump of it is read back, so the fold runs on its
    own output: an inline track and a named-track binding are not repeated,
    and the generated track is not mistaken for a hand-written one.
    """
    obstacles = [
        _obstacle(drive={"radius": RAMP}),
        {**_obstacle(control_id="other"), "drive": {"radius": {"track": "slow"}}},
    ]
    declared = RuntimeControlConfig(tracks={"slow": TrackConfig.model_validate(RAMP)})
    once = collect_obstacle_drivers(obstacles, declared)
    twice = collect_obstacle_drivers(obstacles, once)
    assert twice == once
    assert len(present(twice).bindings) == 2


def _source(**extra):
    return {"type": "monopole", "control_id": "pulse", "amplitude": 0.1, **extra}


def test_a_sources_gain_and_position_go_to_its_forcing_targets() -> None:
    control = collect_source_drivers(
        [_source(drive={"gain": RAMP, "position.x": RAMP})], None
    )
    assert control is not None
    assert sorted(b.target for b in control.bindings) == [
        "forcing.params.sources.pulse.gain",
        "forcing.params.sources.pulse.position.x",
    ]
    assert sorted(control.tracks) == ["pulse.gain", "pulse.position.x"]


def test_a_source_without_a_control_id_is_refused() -> None:
    source = {"type": "monopole", "amplitude": 0.1, "drive": {"gain": RAMP}}
    with pytest.raises(ValueError, match="control_id"):
        collect_source_drivers([source], None)


def test_a_name_a_source_cannot_be_driven_on_is_refused() -> None:
    with pytest.raises(ValueError, match="cannot drive"):
        collect_source_drivers([_source(drive={"width": RAMP})], None)


def test_folding_the_same_sources_twice_is_folding_them_once() -> None:
    sources = [
        _source(drive={"gain": RAMP}),
        _source(control_id="b", drive={"angle": RAMP}),
    ]
    once = collect_source_drivers(sources, None)
    assert collect_source_drivers(sources, once) == once


def test_a_track_and_binding_written_by_hand_in_the_generated_shape_stay() -> None:
    """
    A source with no drive owns no track.

    The pair that a case wrote under the name and target that a drive would generate is
    the case's, and the fold leaves it.
    """
    written = RuntimeControlConfig(
        tracks={"pulse.gain": TrackConfig.model_validate(RAMP)},
        bindings=[
            BindingConfig(
                track="pulse.gain", target="forcing.params.sources.pulse.gain"
            )
        ],
    )

    assert collect_source_drivers([_source()], written) is written


def test_a_drive_that_differs_from_the_track_already_folded_is_refused() -> None:
    """
    A run holds its folded tracks, so a drive that is edited afterwards is not
    silently dropped: the fold refuses it as a track under the same name.
    """
    once = collect_source_drivers([_source(drive={"gain": RAMP})], None)
    retuned = {**RAMP, "y1": 99.0}

    with pytest.raises(ValueError, match="already declared"):
        collect_source_drivers([_source(drive={"gain": retuned})], once)


def test_a_drive_that_names_a_declared_track_is_folded_once() -> None:
    declared = RuntimeControlConfig(tracks={"slow": TrackConfig.model_validate(RAMP)})
    sources = [_source(drive={"gain": {"track": "slow"}})]

    once = collect_source_drivers(sources, declared)
    twice = collect_source_drivers(sources, once)

    assert twice == once
    assert [(b.track, b.target) for b in present(twice).bindings] == [
        ("slow", "forcing.params.sources.pulse.gain")
    ]
