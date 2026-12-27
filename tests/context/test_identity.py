# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/context/identity.py`: the digests that name a run's data, by concern.

The key names the simulation directory, so it moves exactly when the data would differ:
not with the unit system, nor with where the physics dimension was written down.
"""

from __future__ import annotations

import pytest
from neurde.context.identity import Identity
from tests.support.cases import (
    CASE_SOD_SUBSONIC,
    CASE_SOD_TRANSONIC,
    UNIT_VARIANTS,
    compose_case,
)
from tests.support.contexts import case_context, identity_of


def test_identity_key_ignores_the_unit_system() -> None:
    """The same run in two unit systems is the same data, written differently."""
    keys = {
        variant: identity_of(
            case_context(compose_case("testing/minimal", UNIT_VARIANTS[variant]))
        ).key
        for variant in ("lattice", "SI", "CGS")
    }
    assert len(set(keys.values())) == 1, keys


def test_identity_separates_its_concerns() -> None:
    """A grid change moves the numerics digest and leaves the physics alone."""
    coarse = identity_of(
        case_context(compose_case("testing/minimal", UNIT_VARIANTS["lattice"]))
    )
    fine = identity_of(
        case_context(
            compose_case(
                "testing/minimal",
                (
                    *UNIT_VARIANTS["lattice"],
                    "++discretization.spatial.grid=[32,32]",
                ),
            )
        )
    )
    assert fine.numerics != coarse.numerics
    assert fine.physics == coarse.physics
    assert fine.key != coarse.key


def test_identity_key_does_not_move_when_the_dimension_is_defaulted() -> None:
    authored = compose_case(
        "testing/minimal",
        (*UNIT_VARIANTS["lattice"], "++physics.parameters.dimension=2"),
    )
    defaulted = compose_case("testing/minimal", UNIT_VARIANTS["lattice"])
    assert Identity.from_run(authored).key == Identity.from_run(defaulted).key


def _sod_key(overrides: tuple[str, ...] = ()) -> str:
    return Identity.from_run(compose_case(CASE_SOD_SUBSONIC, overrides)).key


def test_the_same_composed_inputs_give_the_same_key() -> None:
    assert _sod_key() == _sod_key()


@pytest.mark.parametrize(
    "override",
    [
        pytest.param("++physics.parameters.prandtl=0.8", id="physics_parameter"),
        pytest.param("++initial_conditions.interface=0.4", id="initial_condition"),
        pytest.param("++discretization.temporal.grid=7", id="temporal_grid"),
        pytest.param("++discretization.spatial.grid=[32]", id="spatial_grid"),
    ],
)
def test_a_changed_physics_or_numerics_leaf_moves_the_key(override: str) -> None:
    assert _sod_key((override,)) != _sod_key()


@pytest.mark.parametrize(
    "override",
    [
        pytest.param("paths.data_root=/elsewhere", id="where_the_data_goes"),
        pytest.param("launch.seed=7", id="launch_seed"),
        pytest.param("launch.compile=true", id="launch_compile"),
        pytest.param("io.save_every_n=3", id="io_cadence"),
        pytest.param("++units=SI", id="unit_system"),
        pytest.param("++id=renamed", id="case_name"),
    ],
)
def test_a_leaf_that_does_not_change_the_data_leaves_the_key_alone(
    override: str,
) -> None:
    assert _sod_key((override,)) == _sod_key()


def _reading(sha256: str) -> Identity:
    return Identity.from_run(
        compose_case(
            CASE_SOD_SUBSONIC,
            (
                "++assets.vp.url='file:///data/vp.segy'",
                f"++assets.vp.sha256={sha256}",
                "++assets.vp.citation='a test'",
            ),
        )
    )


def test_the_data_a_case_reads_is_part_of_its_physics() -> None:
    """A case with no external file keeps its key; one that reads a file is keyed by the
    file's checksum, so a changed file is not the old data."""
    bare = Identity.from_run(compose_case(CASE_SOD_SUBSONIC))
    first, second = _reading("ab" * 32), _reading("cd" * 32)

    assert first.physics != bare.physics
    assert second.physics != first.physics
    assert first.numerics == bare.numerics


@pytest.mark.parametrize(
    "closure",
    [
        pytest.param("{type: bruggeman, exponent: 0.5}", id="effective_viscosity"),
    ],
)
def test_a_closure_a_case_states_is_part_of_its_physics(closure: str) -> None:
    """A homogenized medium's effective viscosity changes the flow, so two runs that
    differ in it are not the same data; the closure's own exponent counts too."""
    medium = ["++porous_medium={value: 0.5}"]
    bare = Identity.from_run(compose_case("testing/minimal_weakly", medium))
    closed = Identity.from_run(
        compose_case(
            "testing/minimal_weakly", [*medium, f"+subgrid.effective={closure}"]
        )
    )
    other = Identity.from_run(
        compose_case(
            "testing/minimal_weakly",
            [*medium, "+subgrid.effective={type: bruggeman, exponent: 1.0}"],
        )
    )

    assert closed.physics != bare.physics
    assert other.physics != closed.physics
    assert closed.numerics == bare.numerics


def test_a_shock_viscosity_a_case_states_is_part_of_its_physics() -> None:
    """A sensor adds a viscosity at a shock, so two runs that differ in it, or in its
    coefficient, are not the same data."""

    def identity(*block: str) -> Identity:
        return Identity.from_run(compose_case("testing/minimal_compressible", block))

    bare = identity()
    weak = identity("+subgrid.shock={type: pressure_sensor, coefficient: 1.0}")
    strong = identity("+subgrid.shock={type: pressure_sensor, coefficient: 2.0}")

    assert weak.physics != bare.physics
    assert strong.physics != weak.physics
    assert weak.numerics == bare.numerics


def test_the_method_of_a_collision_is_part_of_its_physics() -> None:
    """
    The method sets the scale the collision relaxes with, so a run with another one,
    or with plain BGK, is not the same data.

    Its fields are the collision block's, hashed with it.
    """

    def identity(*block: str) -> Identity:
        return Identity.from_run(compose_case("testing/minimal_weakly", block))

    entropic = identity()
    bare = identity("collision=bgk/bgk")
    retuned = identity("++collision.max_iterations=7")

    assert bare.physics != entropic.physics
    assert retuned.physics != entropic.physics
    assert bare.numerics == entropic.numerics


def test_two_cases_differ_by_what_they_are_not_what_they_are_called() -> None:
    """The key comes from the physics, not from the case id above it."""
    subsonic = Identity.from_run(compose_case(CASE_SOD_SUBSONIC))
    transonic = Identity.from_run(compose_case(CASE_SOD_TRANSONIC))
    assert subsonic.key != transonic.key
    assert subsonic.physics != transonic.physics


_BOX_PISTON = "motion/box_piston"


def _piston(*overrides: str) -> Identity:
    return Identity.from_run(compose_case(_BOX_PISTON, overrides))


def test_a_changed_driven_track_moves_the_key_and_only_the_control() -> None:
    """The same case driven differently is different data: the track is the one
    thing the run's physics, numerics and generator digests do not see."""
    slow = _piston("++runtime_control.tracks.face_x.y1=120")
    fast = _piston("++runtime_control.tracks.face_x.y1=160")

    assert fast.control != slow.control
    assert fast.key != slow.key
    assert (fast.physics, fast.numerics, fast.generator) == (
        slow.physics,
        slow.numerics,
        slow.generator,
    )


def test_a_changed_driven_track_moves_the_simulation_directory() -> None:
    """The directory is named at compose, once every block has been folded into the root
    `runtime_control`."""
    slow = compose_case(_BOX_PISTON, ("++runtime_control.tracks.face_x.y1=120",))
    fast = compose_case(_BOX_PISTON, ("++runtime_control.tracks.face_x.y1=160",))

    assert slow.simulation.simulation_subdir != fast.simulation.simulation_subdir


def test_a_run_with_no_runtime_control_has_no_control_digest() -> None:
    identity = Identity.from_run(compose_case("testing/minimal_weakly"))

    assert identity.control is None
    assert identity.as_attrs()["identity_control"] == ""


def test_the_cadence_of_an_alarm_that_stops_the_run_moves_the_key() -> None:
    """Not only tracks: a stop signal trips on its alarm's samples, so the cadence
    decides how long the run goes on."""
    case = "testing/control_steady_stop"
    base = Identity.from_run(compose_case(case))
    slower = Identity.from_run(
        compose_case(case, ("++runtime_control.alarms.flow_delta.every_n=9",))
    )

    assert base.control is not None
    assert slower.control != base.control
    assert slower.key != base.key


def test_how_a_filter_is_computed_leaves_the_key_alone() -> None:
    """
    A dataset is found under the key it had before the field existed.

    The two routes of a filter give the same data. The literal is the key of that time.
    """
    case = "testing/minimal"
    newton = ("collision=entropic/numeric/newton",)

    assert Identity.from_run(compose_case(case)).key == "b8f3c1d5"
    assert (
        Identity.from_run(compose_case(case, newton)).key
        == Identity.from_run(
            compose_case(case, (*newton, "collision.evaluate_on_filtered=false"))
        ).key
    )
