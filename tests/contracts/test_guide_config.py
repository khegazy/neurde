# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The page ``docs/api/config.qmd`` says what its cells and its plugin do.

The cells run as in ``test_tutorial_cells``. The plugin recipe of the page is a static
block, so the test takes the block out of the page text and runs it, with the clean-up that
a plugin test needs: a track left in the registry would stay for the rest of the session.
``library_kinds`` returns the registry as a read-only ``Mapping`` and neurde has no call
that removes a track, so the one helper of ``tests/support/tracks.py`` does that.
``Variants.unregister`` removes a model, so the cell of the page that registers one needs
no helper.
The test also holds the defaults that the tables of the page name, and the names that the
page lists.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from typing import Any, cast

import pytest
from neurde.api.boundaries import FACE_CONFIGS, NESTED_FACE_CONFIGS
from neurde.api.config import (
    AssetSpec,
    BatchNormalizationConfig,
    DiscretizationConfig,
    FigureOutputConfig,
    LatticeConfig,
    NeurdeRunConfig,
    PatchConfig,
    PlotRolloutConfig,
    PlotRolloutStaticConfig,
    PlotsConfig,
    PlotVideoConfig,
    PrecisionConfig,
    RolloutPlotsConfig,
    SimulationConfig,
    SolverRunConfig,
    SpatialDiscretizationConfig,
    Subset,
    TemporalDiscretizationConfig,
    Track,
    TrackKind,
    UnitsConfig,
    Variants,
    build_track,
    kind_from_function,
    library_kinds,
    register_track,
)
from neurde.api.core import Identity
from neurde.api.runtime import LaunchConfig, RuntimeControlConfig, TrackConfig
from neurde.config.tracks import group_digests
from neurde.public import PUBLIC_API
from pydantic import BaseModel, ValidationError
from tests.contracts.test_tutorial_cells import API_GUIDES, run_cells
from tests.support.assertions import narrow, present
from tests.support.tracks import forget_library_track

PAGE = API_GUIDES / "config.qmd"
TAG = "gust"
BLOCK = re.compile(r"^```python\n(# plugin: track\n.*?)^```", re.DOTALL | re.MULTILINE)
Refused = Callable[[Callable[[], object]], str | None]
Key = Callable[[SolverRunConfig], str]
TrackRun = Callable[..., SolverRunConfig]
SodCase = Callable[..., SimulationConfig]
Step = Callable[..., Any]


def plugin_source() -> str:
    """The code of the plugin block of the page."""
    found = BLOCK.findall(PAGE.read_text())
    assert len(found) == 1, "the page holds exactly one plugin block"
    return found[0]


def run_plugin(namespace: dict[str, object]) -> None:
    """Run the plugin block of the page in *namespace*."""
    source = compile(plugin_source(), "api-config plugin", "exec", dont_inherit=True)
    exec(source, namespace)  # noqa: S102


@contextmanager
def registered_plugin() -> Generator[dict[str, object]]:
    """Run the plugin block, and take what it registered away after."""
    namespace: dict[str, object] = {"__name__": "plugin_gust"}
    try:
        run_plugin(namespace)
        yield namespace
    finally:
        forget_library_track(TAG)


@pytest.fixture(scope="module")
def page() -> dict[str, object]:
    """The namespace that the cells of the page leave."""
    return run_cells(PAGE.read_text(), PAGE.stem)


@pytest.fixture
def gust() -> Iterator[dict[str, object]]:
    """The plugin of the page, registered for one test."""
    with registered_plugin() as namespace:
        yield namespace


def refused(page: dict[str, object]) -> Refused:
    """The helper of the page that returns the first message of a refusal."""
    return cast(Refused, page["refused"])


def test_the_page_lists_every_name_of_the_module() -> None:
    text = PAGE.read_text()
    missing = [
        name
        for name in PUBLIC_API["neurde.api.config"]
        if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text)
    ]

    assert missing == []


def test_the_defaults_that_the_tables_name_are_the_defaults_of_the_models() -> None:
    assert PrecisionConfig().dtype == "torch.float64"
    assert PrecisionConfig().amp_enabled is False
    assert PrecisionConfig().amp_dtype == "bf16"
    data_normalization = NeurdeRunConfig.model_fields["data_normalization"]
    assert data_normalization.get_default(call_default_factory=True).type == "none"
    assert BatchNormalizationConfig().per_channel is False
    plots = PlotsConfig()
    assert plots.backend == "matplotlib"
    assert (plots.output.format, plots.output.dpi) == ("png", 150)
    assert plots.error_log_scale is False
    assert (plots.training, plots.forecast, plots.video, plots.simulate) == (
        None,
        None,
        None,
        None,
    )
    assert PlotVideoConfig().fps == 30
    assert LaunchConfig().device == "cuda"
    assert LatticeConfig(type="d2q9").type == "D2Q9"
    with pytest.raises(ValidationError):
        FigureOutputConfig(dpi=0)


def test_the_case_of_the_page_is_a_finite_volume_gas_that_survives_a_json_round_trip(
    page: dict[str, object],
) -> None:
    run_cfg = narrow(page["run_cfg"], SolverRunConfig)
    back = SolverRunConfig.model_validate_json(run_cfg.model_dump_json())

    assert back == run_cfg
    assert run_cfg.simulation_name == "config_guide"
    assert run_cfg.simulation.solver.type == "finite_volume"
    assert run_cfg.precision.dtype == "torch.float64"
    assert run_cfg.deploy is False
    assert run_cfg.runtime_control is None


def test_the_refusals_of_the_page_are_the_ones_it_prints(
    page: dict[str, object],
) -> None:
    refuse = refused(page)
    sod_case = cast(SodCase, page["sod_case"])
    case = narrow(page["case"], SimulationConfig)
    no_length = narrow(page["no_length"], DiscretizationConfig)

    misspelt = {"simulation": case, "presision": PrecisionConfig()}
    assert refuse(lambda: SolverRunConfig.model_validate(misspelt)) == (
        "Extra inputs are not permitted"
    )
    assert "must be type: data, or provide length" in str(
        refuse(lambda: sod_case(discretization=no_length))
    )
    assert "Non-uniform resolution across dimensions" in str(
        refuse(
            lambda: SpatialDiscretizationConfig(
                grid=[64, 32], length=[1.0, 1.0], unit="-"
            )
        )
    )
    assert str(refuse(lambda: UnitsConfig(system="custom"))).endswith(
        "the fundamental units must be provided"
    )
    assert refuse(lambda: FigureOutputConfig(dpi=0)) == "Input should be greater than 0"
    assert "a refinement ratio is at least 2" in str(
        refuse(lambda: PatchConfig(lo=[2], hi=[6], ratio=1))
    )
    assert "describe different runs" in str(
        refuse(
            lambda: TemporalDiscretizationConfig(
                grid=10, length=1.0, resolution=0.5, unit="-"
            )
        )
    )


def test_two_of_three_grid_numbers_give_the_third(
    page: dict[str, object],
) -> None:
    space = narrow(page["space"], SpatialDiscretizationConfig)
    from_length = narrow(page["from_length"], SpatialDiscretizationConfig)
    fixed = narrow(page["fixed"], TemporalDiscretizationConfig)
    optimal = narrow(page["optimal"], DiscretizationConfig)

    assert (space.grid, space.length, space.resolution) == ([64, 32], [16.0, 8.0], 0.25)
    assert from_length.grid == [8, 4]
    assert fixed.grid == 400
    assert present(fixed.length) == pytest.approx(0.4)
    assert optimal.spatial.grid is None
    assert present(optimal.optimal).tau_target == 0.7


def test_the_three_discretization_models_refuse_an_unknown_key_and_name_it() -> None:
    axis = {"grid": [8], "length": [1.0], "unit": "-"}
    time = {"grid": 10, "length": 1.0, "unit": "-"}
    blocks = {
        SpatialDiscretizationConfig: {**axis, "resolutoin": 2},
        TemporalDiscretizationConfig: {**time, "resolutoin": 2},
        DiscretizationConfig: {
            "spatial": axis,
            "temporal": time,
            "resolutoin": 2,
        },
    }

    for model, given in blocks.items():
        with pytest.raises(ValidationError) as caught:
            model.model_validate(given)
        error = caught.value.errors()[0]
        assert (error["loc"], error["msg"]) == (
            ("resolutoin",),
            "Extra inputs are not permitted",
        )


def test_a_fluid_name_resolves_to_its_density_in_the_unit_system_of_the_run(
    page: dict[str, object],
) -> None:
    si = narrow(page["si"], UnitsConfig)
    cgs = narrow(page["cgs"], UnitsConfig)
    custom = narrow(page["custom"], UnitsConfig)

    assert si.density_gauge == pytest.approx(997.0)
    assert cgs.density_gauge == pytest.approx(0.997)
    assert si.symbols["pressure"] == "Pa"
    assert cgs.symbols["pressure"] == "Ba"
    assert custom.symbols["length"] == "ft"


def test_a_float32_run_steps_in_single_precision(page: dict[str, object]) -> None:
    step = cast(Step, page["step"])
    case = narrow(page["case"], SimulationConfig)
    double = step(SolverRunConfig(simulation=case), steps=3).observables
    single = step(
        SolverRunConfig(simulation=case, precision=PrecisionConfig(dtype="float32")),
        steps=3,
    ).observables

    assert str(double["density"].dtype) == "torch.float64"
    assert str(single["density"].dtype) == "torch.float32"
    assert int(single["time_index"]) == 3


def test_the_grid_the_precision_and_a_track_change_the_key_and_the_units_do_not(
    page: dict[str, object],
) -> None:
    key = cast(Key, page["key"])
    sod_case = cast(SodCase, page["sod_case"])
    case = narrow(page["case"], SimulationConfig)
    run_cfg = narrow(page["run_cfg"], SolverRunConfig)
    controlled = narrow(page["controlled"], SolverRunConfig)
    explicit = narrow(page["explicit"], SolverRunConfig)
    base = key(run_cfg)

    assert len(base) == 8
    assert key(SolverRunConfig(simulation=sod_case(units="none"))) == base
    assert key(SolverRunConfig(simulation=sod_case(grid=32))) != base
    assert key(
        SolverRunConfig(simulation=case, precision=PrecisionConfig(dtype="float32"))
    ) != (base)
    assert key(
        SolverRunConfig(simulation=case, runtime_control=RuntimeControlConfig())
    ) == (base)
    assert key(controlled) != base
    assert key(explicit) == key(controlled)
    assert Identity.from_run(run_cfg).control is None
    assert Identity.from_run(controlled).control is not None
    swing = present(controlled.runtime_control).tracks["swing"]
    assert swing.model_extra == {
        "amp": 0.1,
        "omega": 3.14,
        "center": 0.0,
        "phase": 0.0,
    }


def test_a_refined_patch_belongs_to_the_simulate_task_alone(
    page: dict[str, object],
) -> None:
    refined = narrow(page["refined"], SimulationConfig)
    app = narrow(page["app"], NeurdeRunConfig)

    assert isinstance(app, SolverRunConfig)
    assert getattr(app, "task").name == "simulate"  # noqa: B009
    assert present(refined.refinement).ratio == 2
    with pytest.raises(ValidationError, match="coarse_grain reads no patch"):
        NeurdeRunConfig(simulation=refined, task=cast(Any, {"name": "coarse_grain"}))


def test_the_assets_of_the_page_name_the_cached_file(page: dict[str, object]) -> None:
    asset = narrow(page["asset"], AssetSpec)
    refuse = refused(page)

    assert asset.filename == "reference.h5"
    assert str(
        refuse(
            lambda: AssetSpec(
                url="ftp://example.org/a.h5", sha256="a" * 64, citation="x"
            )
        )
    ).startswith("Value error, url 'ftp://example.org/a.h5' must start with")


def test_a_track_of_a_run_is_checked_against_its_function(
    page: dict[str, object],
) -> None:
    track_run = cast(TrackRun, page["track_run"])

    with pytest.raises(ValidationError, match="phse"):
        track_run(type="sine", amp=0.1, omega=3.14, phse=0.0)
    with pytest.raises(ValidationError, match=r"unknown track type \['wobble'\]"):
        track_run(type="wobble")


def test_a_track_kind_fills_the_defaults_and_names_the_track_it_refuses(
    page: dict[str, object],
) -> None:
    kind = narrow(page["kind"], TrackKind)
    pulse = cast(Callable[..., float], page["pulse"])

    assert kind.origin == "library"
    assert kind.function is pulse
    assert set(kind.params.model_fields) == {"peak", "width", "height"}
    assert kind.bind("gust", {"peak": 2, "width": 1}) == {
        "peak": 2.0,
        "width": 1.0,
        "height": 1.0,
    }
    with pytest.raises(ValueError, match=r"track 'gust' \(type 'pulse'\)"):
        kind.bind("gust", {"peak": 2})


def test_kind_from_function_refuses_a_signature_that_a_track_cannot_have(
    page: dict[str, object],
) -> None:
    positional = cast(Callable[..., float], page["positional"])
    unannotated = cast(Callable[..., float], page["unannotated"])

    with pytest.raises(TypeError, match="must be keyword-only"):
        kind_from_function("bad", positional, origin="library")
    with pytest.raises(TypeError, match="needs a type annotation"):
        kind_from_function("bad", unannotated, origin="library")
    with pytest.raises(TypeError, match="must take the clock as its first argument"):
        kind_from_function("bad", lambda: 0.0, origin="library")


def test_the_registry_of_the_library_lists_the_types_that_the_page_names(
    page: dict[str, object],
) -> None:
    kinds = library_kinds()

    assert {"sine", "linear", "constant"} <= set(kinds)
    assert set(cast(list[str], page["library_tags"])) <= set(kinds)
    assert all(kind.origin == "library" for kind in kinds.values())
    assert "pulse" not in kinds


def test_build_track_binds_a_config_to_the_function_of_its_type_in_scope(
    page: dict[str, object],
) -> None:
    kind = narrow(page["kind"], TrackKind)
    track = narrow(page["pulse_track"], Track)

    assert track.kind is kind
    assert track.time_base == "accepted_step"
    assert track.params == {"peak": 2.0, "width": 1.0, "height": 1.0}
    assert track.value(t=99.0, accepted_step=2) == 1.0
    assert track.value(t=2.0, accepted_step=9) == 0.0
    with pytest.raises(ValueError, match="unknown track type 'pulse' for 'gust'"):
        build_track("gust", TrackConfig(type="pulse", peak=2.0, width=1.0))


def test_a_variants_registry_builds_the_model_that_the_tag_of_a_block_names(
    page: dict[str, object],
) -> None:
    laws = cast(Variants[BaseModel], page["laws"])
    linear = cast(type[BaseModel], page["LinearLaw"])
    square = cast(type[BaseModel], page["SquareLaw"])
    other = cast(type[BaseModel], page["OtherLinear"])

    assert laws.models == {"linear": linear, "square": square, "quad": square}
    assert laws.validate({"type": "linear", "slope": 2}) == linear.model_validate(
        {"slope": 2.0}
    )
    assert type(laws.validate({"type": "quad"})) is square
    with pytest.raises(ValueError, match="unknown law type 'cubic'"):
        laws.validate({"type": "cubic"})
    with pytest.raises(ValueError, match="law config 'linear' is already registered"):
        laws.register(other)
    assert laws.models["linear"] is linear


def test_a_subset_takes_the_models_that_extend_its_marker(
    page: dict[str, object],
) -> None:
    laws = cast(Variants[BaseModel], page["laws"])
    leaves = cast(Subset[BaseModel], page["leaves"])
    square = cast(type[BaseModel], page["SquareLaw"])

    assert leaves.variants is laws
    assert leaves.models == {"square": square, "quad": square}
    assert type(leaves.validate({"type": "square"})) is square
    with pytest.raises(ValueError, match="is not one that this block takes"):
        leaves.validate({"type": "linear"})


def test_unregister_removes_a_model_under_every_tag_it_answers_to(
    page: dict[str, object],
) -> None:
    laws = cast(Variants[BaseModel], page["laws"])
    leaves = cast(Subset[BaseModel], page["leaves"])
    linear = cast(type[BaseModel], page["LinearLaw"])
    square = cast(type[BaseModel], page["SquareLaw"])

    assert laws.unregister("quad") is square
    assert laws.models == {"linear": linear}
    assert leaves.models == {}
    with pytest.raises(ValueError, match="no law config is registered under 'quad'"):
        laws.unregister("quad")
    laws.register(square)
    assert laws.models == {"linear": linear, "square": square, "quad": square}
    assert leaves.models == {"square": square, "quad": square}


def test_the_live_registries_of_the_boundary_faces_are_a_variants_and_a_subset() -> (
    None
):
    assert isinstance(FACE_CONFIGS, Variants)
    assert isinstance(NESTED_FACE_CONFIGS, Subset)
    assert NESTED_FACE_CONFIGS.variants is FACE_CONFIGS
    assert set(NESTED_FACE_CONFIGS.models) <= set(FACE_CONFIGS.models)


def test_the_rollout_plots_block_defaults_to_a_video_and_refuses_an_unknown_mode(
    page: dict[str, object],
) -> None:
    visualize = narrow(page["visualize"], RolloutPlotsConfig)
    snapshot = narrow(page["snapshot"], PlotRolloutConfig)
    refuse = refused(page)

    assert visualize.backend == "matplotlib"
    assert visualize.rollout.mode == "video"
    assert visualize.rollout.time_indices == [-1]
    assert visualize.rollout.static == PlotRolloutStaticConfig()
    assert visualize.rollout.static.layout == "panels"
    assert (snapshot.mode, snapshot.fields) == ("snapshot", ["density"])
    assert dict(snapshot.static.y_scales) == {"density": "log"}
    assert refuse(lambda: PlotRolloutConfig.model_validate({"mode": "gif"})) == (
        "Input should be 'snapshot' or 'video'"
    )
    assert refuse(
        lambda: PlotRolloutStaticConfig.model_validate({"layout": "grid"})
    ) == ("Input should be 'panels' or 'row'")


def test_the_plugin_block_registers_one_library_track(
    gust: dict[str, object],
) -> None:
    kind = library_kinds()[TAG]

    assert isinstance(kind, TrackKind)
    assert kind.origin == "library"
    assert kind.function is gust["gust"]
    assert kind.check is gust["check_gust"]
    assert kind.ends_at is None
    assert set(kind.params.model_fields) == {"peak", "width", "height"}
    assert kind.params.model_fields["height"].default == 1.0


def test_the_plugin_function_is_returned_unchanged_by_the_decorator(
    gust: dict[str, object],
) -> None:
    function = cast(Callable[..., float], gust["gust"])

    assert function(2.0, peak=2.0, width=0.5) == 1.0
    assert function(2.0, peak=2.0, width=0.5, height=3.0) == 3.0
    assert function(3.0, peak=2.0, width=0.5) == pytest.approx(0.1353352832366127)


def test_a_case_names_the_plugin_track_and_the_run_fills_its_defaults(
    page: dict[str, object], gust: dict[str, object]
) -> None:
    del gust
    track_run = cast(TrackRun, page["track_run"])
    run_cfg = track_run(type="gust", peak=2.0, width=0.5)

    tracked = present(run_cfg.runtime_control).tracks["swing"]
    assert tracked.type == "gust"
    assert tracked.time == "physical_time"
    assert tracked.model_extra == {"peak": 2.0, "width": 0.5, "height": 1.0}


def test_the_plugin_track_reads_the_clock_that_its_time_base_chooses(
    gust: dict[str, object],
) -> None:
    del gust
    physical = build_track(
        "pulse", TrackConfig(type=TAG, peak=2.0, width=0.5, height=3.0)
    )
    stepped = build_track(
        "pulse",
        TrackConfig(type=TAG, time="accepted_step", peak=2.0, width=0.5, height=3.0),
    )

    assert physical.value(t=2.0, accepted_step=99) == 3.0
    assert stepped.value(t=99.0, accepted_step=2) == 3.0
    assert physical.ends_at is None


def test_the_plugin_check_refuses_a_width_of_zero_and_names_the_track(
    page: dict[str, object], gust: dict[str, object]
) -> None:
    del gust
    track_run = cast(TrackRun, page["track_run"])

    with pytest.raises(ValidationError) as caught:
        track_run(type="gust", peak=2.0, width=0.0)

    message = caught.value.errors()[0]["msg"]
    assert "track 'swing' (type 'gust')" in message
    assert "width must be above zero, got 0.0" in message


def test_a_second_registration_of_the_tag_raises(gust: dict[str, object]) -> None:
    del gust

    with pytest.raises(ValueError, match="track type 'gust' is already registered"):
        run_plugin({"__name__": "plugin_gust_again"})


def test_a_plugin_track_changes_the_key_and_has_no_function_fingerprint(
    page: dict[str, object], gust: dict[str, object]
) -> None:
    del gust
    key = cast(Key, page["key"])
    track_run = cast(TrackRun, page["track_run"])
    run_cfg = track_run(type="gust", peak=2.0, width=0.5)
    wider = track_run(type="gust", peak=2.0, width=0.6)

    assert key(run_cfg) != key(narrow(page["run_cfg"], SolverRunConfig))
    assert key(run_cfg) != key(wider)
    assert group_digests(run_cfg.runtime_control, run_cfg.simulation_name) == {}


def test_a_changed_plugin_function_keeps_its_key_and_a_new_name_changes_it(
    page: dict[str, object], gust: dict[str, object]
) -> None:
    del gust
    key = cast(Key, page["key"])
    track_run = cast(TrackRun, page["track_run"])
    before = key(track_run(type="gust", peak=2.0, width=0.5))

    def changed(x: float, *, peak: float, width: float, height: float = 1.0) -> float:
        return height * (x - peak) * width

    forget_library_track(TAG)
    try:
        register_track(TAG)(changed)
        same_name = key(track_run(type="gust", peak=2.0, width=0.5))
    finally:
        forget_library_track(TAG)
    try:
        register_track("gust_v2")(changed)
        new_name = key(track_run(type="gust_v2", peak=2.0, width=0.5))
    finally:
        forget_library_track("gust_v2")

    assert same_name == before
    assert new_name != before


def test_the_plugin_leaves_no_trace_once_it_is_taken_away(
    page: dict[str, object],
) -> None:
    track_run = cast(TrackRun, page["track_run"])
    with registered_plugin():
        assert TAG in library_kinds()

    assert TAG not in library_kinds()
    with pytest.raises(ValidationError, match=r"unknown track type \['gust'\]"):
        track_run(type="gust", peak=2.0, width=0.5)
