# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The page ``docs/api/runtime.qmd`` says what its cells and its plugin do.

The cells run as in ``test_tutorial_cells``. The curriculum recipe and the compose block of
the page are static, so the test takes each block out of the page text and runs it. The recipe
runs with the clean-up that a plugin test needs, because a curriculum left in the registry
would stay for the rest of the session. The test also holds the defaults and the tags that the
tables of the page name, and the names that the page lists.
"""

from __future__ import annotations

import contextlib
import io
import re
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import neurde.api.runtime as runtime_api
import numpy as np
import pytest
from neurde.campaigns.grid.manifest import GridManifest, PlannedPoint, PointState
from neurde.checkpoints.site import CheckpointSite
from neurde.config.common.rollout_backends import (
    ROLLOUT_BACKEND_REGISTRY,
    register_rollout_backend,
)
from neurde.config.components.conservation_monitor import (
    ConservationMonitorConfig,
)
from neurde.config.components.io import IOConfig
from neurde.config.components.launch import (
    DistributedConfig,
    LaunchConfig,
    SlurmLaunchConfig,
    TrackerConfig,
)
from neurde.config.components.runtime_control import (
    AlarmConfig,
    SignalConfig,
    WhenConfig,
)
from neurde.config.components.runtime_logging import RuntimeLoggingConfig
from neurde.config.components.training import (
    CurriculumConfig,
    DatasetTrainConfig,
    FlopEstimateConfig,
    GradientClippingConfig,
    OptimizerConfig,
    SchedulerConfig,
    TrainerTrainConfig,
    TrainingLoopConfig,
)
from neurde.config.task_models import OptimizeGridTaskConfig, TaskConfig
from neurde.data.coarse_graining.config import CoarseGrainConfig
from neurde.io.rollout.read.file import open_rollout_file
from neurde.io.rollout.read.grouped import GroupedRolloutReader, StoredArray
from neurde.io.rollout.write import write_flat_array_file
from neurde.logging import NeurdeProcessLog
from neurde.public import PUBLIC_API
from neurde.runtime.distributed.layout import DomainDecomposition
from neurde.training.curriculum import (
    CURRICULUM_REGISTRY,
    Curriculum,
    CurriculumUpdate,
    build_curriculum,
    register_curriculum,
)
from neurde.training.deps import resolve_training_loop_budget
from pydantic import TypeAdapter, ValidationError
from tests.contracts.test_tutorial_cells import API_GUIDES, run_cells
from tests.support.assertions import narrow, present

PAGE = API_GUIDES / "runtime.qmd"
TAG = "ramp"
LOGGER = NeurdeProcessLog.null("neurde.tests.guide_runtime")
BLOCK = r"^```python\n(# {kind}: .*?\n.*?)^```"
PLUGIN = re.compile(BLOCK.format(kind="plugin"), re.DOTALL | re.MULTILINE)
COMPOSE = re.compile(BLOCK.format(kind="compose"), re.DOTALL | re.MULTILINE)
TASK_ROW = re.compile(r"^\| `(\w+TaskConfig)`\s*\| `(\w+)`", re.MULTILINE)


def block(pattern: re.Pattern[str]) -> str:
    """The one static block of the page that *pattern* finds."""
    found = pattern.findall(PAGE.read_text())
    assert len(found) == 1, "the page holds exactly one block of this kind"
    return found[0]


@contextmanager
def registered_plugin() -> Generator[dict[str, object]]:
    """Run the recipe of the page, and take its curriculum out of the registry after."""
    namespace: dict[str, object] = {"__name__": "plugin_ramp"}
    try:
        exec(compile(block(PLUGIN), "api-runtime plugin", "exec"), namespace)  # noqa: S102
        yield namespace
    finally:
        CURRICULUM_REGISTRY.pop(TAG, None)


@pytest.fixture(scope="module")
def page() -> dict[str, object]:
    """The namespace that the cells of the page leave."""
    return run_cells(PAGE.read_text(), PAGE.stem)


@pytest.fixture
def ramp() -> Iterator[dict[str, object]]:
    """The curriculum of the page, registered for one test."""
    with registered_plugin() as namespace:
        yield namespace


def ramp_config(
    pred_lengths: list[int], n_epochs: list[int] | None = None
) -> CurriculumConfig:
    """A config that names the curriculum of the recipe."""
    return CurriculumConfig(
        type=TAG,
        pred_lengths=pred_lengths,
        N_epochs=n_epochs or [1] * len(pred_lengths),
    )


def train_budget(loop: TrainingLoopConfig) -> tuple[int, CurriculumConfig | None]:
    """The epoch budget and the curriculum that the trainer reads from *loop*."""
    return resolve_training_loop_budget(
        model_type="solver",
        train_config=TrainerTrainConfig(
            loop=loop,
            dataset=DatasetTrainConfig(),
            optimizer=OptimizerConfig(type="AdamW", lr=1e-3),
            scheduler=SchedulerConfig(type="StepLR"),
        ),
    )


def test_the_page_lists_every_name_of_the_module() -> None:
    text = PAGE.read_text()
    missing = [
        name
        for name in PUBLIC_API["neurde.api.runtime"]
        if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text)
    ]

    assert missing == []


def test_the_task_table_names_the_tag_of_each_task() -> None:
    rows = dict(TASK_ROW.findall(PAGE.read_text()))

    assert len(rows) == 10
    for name, tag in rows.items():
        task = getattr(runtime_api, name)
        assert task.model_fields["name"].default == tag


def test_the_defaults_that_the_tables_name_are_the_defaults_of_the_code() -> None:
    launch = LaunchConfig()
    clipping = GradientClippingConfig()

    assert (launch.device, launch.seed, launch.compile) == ("cuda", 2025, False)
    assert SlurmLaunchConfig().time == "04:00:00"
    assert TrackerConfig().enabled is False
    distributed = DistributedConfig()
    assert (distributed.is_distributed, distributed.is_slurm, distributed.backend) == (
        False,
        False,
        "auto",
    )
    assert RuntimeLoggingConfig().every_n == 500
    monitor = ConservationMonitorConfig()
    assert (monitor.enabled, monitor.action) == (False, "warn")
    assert monitor.mass_rel == 1e-8
    assert monitor.momentum_rel is None
    assert monitor.energy_rel is None
    assert AlarmConfig(quantity="density").reduce == "mean"
    assert WhenConfig(alarm="a", op=">", value=1.0).hold == 1
    signal = SignalConfig(when=WhenConfig(alarm="a", op=">", value=1.0), do={})
    assert (signal.edge, signal.once) == ("rising", True)
    assert OptimizeGridTaskConfig().write_preprocessing is True
    assert FlopEstimateConfig().backward_multiplier == 2.0
    assert (clipping.enabled, clipping.mode, clipping.warmup_steps) == (
        True,
        "zscore",
        100,
    )
    assert CurriculumUpdate(pred_length=1).reset_best_valid_loss is False
    assert list(ROLLOUT_BACKEND_REGISTRY)[:2] == ["hdf5", "adios2"]
    assert [state.value for state in PointState] == [
        "complete",
        "failed",
        "submitted",
        "pending",
        "blocked",
    ]


def test_the_run_of_the_page_saves_every_fifth_step(
    page: dict[str, object],
) -> None:
    io_config = cast(Any, page["run_cfg"]).io

    assert (io_config.backend, io_config.save_every_n) == ("hdf5", 5)
    assert io_config.save_results is True
    assert io_config.use_fill_value is True


def test_a_decomposed_rank_owns_its_brick_and_the_page_prints_it(
    page: dict[str, object],
) -> None:
    decomposition = narrow(page["decomposition"], DomainDecomposition)

    assert decomposition.mesh_shape == (2, 2)
    assert decomposition.mesh_coords == (1, 1)
    assert decomposition.local_grid == (32, 16)
    assert decomposition.global_start == (32, 16)
    assert decomposition.global_end == (64, 32)
    assert decomposition.halo_widths == (2, 2)
    assert decomposition.axis_neighbors[0].minus == decomposition.axis_neighbors[0].plus
    assert decomposition.spatial_slice == (slice(32, 64), slice(16, 32))


def test_the_decomposition_refusals_are_the_ones_the_page_names(
    page: dict[str, object],
) -> None:
    refusals = cast(dict[str, Callable[[], object]], page["decomposition_refusals"])
    messages: dict[str, str] = {}
    for name, build in refusals.items():
        with pytest.raises(ValueError) as caught:
            build()
        messages[name] = str(caught.value)

    assert (
        "domain_decomposition.enabled=true" in messages["four ranks, decomposition off"]
    )
    assert (
        messages["a mesh of six ranks for four"]
        == "mesh_shape product (6) must equal world_size (4)"
    )


def test_the_fft_helpers_of_the_page_give_what_it_prints(
    page: dict[str, object],
) -> None:
    components = cast(list[Any], page["components"])

    assert components[0].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert cast(Any, page["magnitude"]).tolist() == [0.0, 1.0, 2.0, 3.0]


def test_the_blocks_of_the_page_refuse_what_it_prints(page: dict[str, object]) -> None:
    refusals = cast(dict[str, Callable[[], object]], page["refusals"])
    messages: dict[str, str] = {}
    for name, build in refusals.items():
        with pytest.raises(ValidationError) as caught:
            build()
        messages[name] = caught.value.errors()[0]["msg"]

    assert messages["a binding with a track and a value"].endswith(
        "binding requires exactly one of track or value"
    )
    assert messages["a launch with an unknown key"] == "Extra inputs are not permitted"
    assert "unknown rollout backend 'nope'" in messages["a backend nobody registered"]
    assert "got 3" in messages["a burst longer than its period"]
    assert messages["a visualize task without its file"] == "Field required"


def test_the_task_union_picks_the_model_that_its_name_tags(
    page: dict[str, object],
) -> None:
    task = page["task"]

    assert type(task).__name__ == "SimulateTaskConfig"
    assert cast(Any, task).name == "simulate"
    assert TypeAdapter(TaskConfig).validate_python({"name": "verify"}).name == "verify"


def test_the_rollout_of_the_page_holds_the_saved_steps_and_no_other(
    page: dict[str, object],
) -> None:
    steps = 10
    saved = [s for s in range(1, steps + 1) if s == 1 or s % 5 == 0 or s == steps]
    slots = cast(list[int], page["slots"])
    times = cast(list[float], page["times"])
    density = cast(Any, page["density"])
    meta = cast(Any, page["meta"])

    # A save of step 1 lands in slot 0. The page saves every fifth step, so step 1 is
    # slot 0 and steps 5 and 10 are slots 4 and 9.
    assert slots == [0, 4, 9]
    assert [s - 1 for s in saved if s != 1] == [4, 9]
    assert meta.n_times == steps
    assert meta.backend == "hdf5"
    assert times == sorted(times)
    assert times[0] > 0.0
    assert density.shape == (16,)
    assert density.dtype.name == "float64"
    assert float(density.min()) == pytest.approx(0.124856, abs=1e-6)
    assert 1.0 < float(density.max()) < 1.001


def test_the_reader_of_the_page_lists_the_arrays_and_reads_the_painted_state(
    page: dict[str, object],
) -> None:
    arrays = cast(dict[str, StoredArray], page["arrays"])
    initial = cast(Any, page["initial"])

    assert arrays["observables/density"].shape == (1, 1, 10, 16)
    assert arrays["observables/density"].nbytes == 10 * 16 * 8
    assert arrays["initial_conditions/observables/density"].shape == (1, 1, 1, 16)
    assert initial.shape == (1, 1, 1, 16)
    assert float(initial.min()) == pytest.approx(0.125)
    assert float(initial.max()) == pytest.approx(1.0)


def test_a_recorder_with_no_file_names_no_backend(page: dict[str, object]) -> None:
    recorder = cast(Any, page["recorder"])
    solver = cast(Any, page["solver"])

    assert recorder.backend_name == "none"
    assert recorder.context is solver.context
    assert solver.name == "finite_volume"


def test_the_curriculum_cell_steps_through_the_horizons_that_it_prints(
    page: dict[str, object],
) -> None:
    config = narrow(page["curriculum_config"], CurriculumConfig)
    loop = narrow(page["loop"], TrainingLoopConfig)
    horizons = cast(list[int], page["horizons"])
    changes = cast(list[tuple[int, int, bool]], page["changes"])

    assert train_budget(loop) == (page["budget"], config) == (6, config)
    assert horizons == [1, 1, 5, 5, 10, 10, 10]
    assert horizons == sorted(horizons)
    assert set(horizons) == set(config.pred_lengths)
    assert changes == [(2, 5, True), (4, 10, True)]
    # A stage lasts its N_epochs: epoch e trains at the horizon that held before it ended.
    trained = horizons[:-1]
    assert [trained.count(h) for h in config.pred_lengths] == config.N_epochs
    assert cast(Curriculum, page["curriculum"]).state_dict() == {
        "pred_lengths": [10],
        "N_epochs": [2],
        "last_change": 2,
        "pred_length": 10,
    }
    assert loop.curriculum == config
    assert CURRICULUM_REGISTRY["explicit"] is type(page["curriculum"])
    assert isinstance(page["curriculum"], Curriculum)


def test_a_checkpoint_site_moves_down_one_directory(page: dict[str, object]) -> None:
    site = narrow(page["site"], CheckpointSite)
    closure = narrow(page["closure"], CheckpointSite)

    assert closure.root is not None
    assert site.root is not None
    assert Path(closure.root) == Path(site.root) / "closure"
    assert closure.tag == site.tag == "run"
    assert CheckpointSite().child("closure").root is None


def test_the_manifest_of_the_page_round_trips_and_reads_the_state_of_a_point(
    page: dict[str, object],
) -> None:
    manifest = narrow(page["manifest"], GridManifest)
    loaded = narrow(page["loaded"], GridManifest)
    submitted = narrow(page["submitted"], PlannedPoint)
    follower = narrow(page["follower"], PlannedPoint)

    assert loaded == manifest
    assert page["written"] == cast(Any, page["written"]).parent / "manifest.json"
    assert [point.state() for point in loaded.points] == [PointState.PENDING] * 2
    assert submitted.state() is PointState.SUBMITTED
    assert follower.launch_params() == {"paths.resume_from": follower.after[0].run_dir}


def test_the_compose_block_composes_the_run_that_it_prints() -> None:
    namespace: dict[str, object] = {"__name__": "compose_guide"}
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(block(COMPOSE), "api-runtime compose", "exec"), namespace)  # noqa: S102

    assert out.getvalue().strip() == "minimal simulate 5 cpu"


def test_the_plugin_block_registers_one_curriculum(ramp: dict[str, object]) -> None:
    cls = narrow(ramp["RampCurriculum"], type)

    assert CURRICULUM_REGISTRY[TAG] is cls
    assert issubclass(cls, Curriculum)
    assert list(CURRICULUM_REGISTRY) == ["explicit", TAG]


def test_a_config_that_names_the_plugin_builds_it(ramp: dict[str, object]) -> None:
    curriculum = build_curriculum(ramp_config([2, 5]), logger=LOGGER)

    assert type(curriculum) is ramp["RampCurriculum"]
    assert curriculum.pred_length == 2


def test_the_plugin_ramps_the_horizon_one_step_for_each_epoch(
    ramp: dict[str, object],
) -> None:
    curriculum = build_curriculum(ramp_config([2, 5]), logger=LOGGER)

    first = curriculum.bootstrap(epoch=0, dataset_pred_length=1)
    held = curriculum.bootstrap(epoch=0, dataset_pred_length=2)
    updates = [
        curriculum.on_epoch_end(
            epoch=epoch, valid_loss=None, valid_loader_pred_length=2
        )
        for epoch in range(1, 6)
    ]

    assert first == CurriculumUpdate(pred_length=2)
    assert held is None
    assert [u.pred_length if u else None for u in updates] == [3, 4, 5, None, None]
    assert curriculum.pred_length == 5


def test_the_update_forgets_the_best_loss_when_the_validation_horizon_differs(
    ramp: dict[str, object],
) -> None:
    curriculum = build_curriculum(ramp_config([2, 5]), logger=LOGGER)
    curriculum.bootstrap(epoch=0, dataset_pred_length=2)

    same = curriculum.on_epoch_end(epoch=1, valid_loss=1.0, valid_loader_pred_length=3)
    other = curriculum.on_epoch_end(epoch=2, valid_loss=1.0, valid_loader_pred_length=1)

    assert same == CurriculumUpdate(pred_length=3, reset_best_valid_loss=False)
    assert other == CurriculumUpdate(pred_length=4, reset_best_valid_loss=True)


def test_the_state_of_the_plugin_resumes_the_saved_horizon(
    ramp: dict[str, object],
) -> None:
    first = build_curriculum(ramp_config([2, 5]), logger=LOGGER)
    first.bootstrap(epoch=0, dataset_pred_length=2)
    first.on_epoch_end(epoch=1, valid_loss=None, valid_loader_pred_length=2)
    resumed = build_curriculum(ramp_config([2, 5]), logger=LOGGER)

    resumed.load_state_dict(first.state_dict())

    assert first.state_dict() == {"pred_length": 3}
    assert resumed.pred_length == 3
    assert resumed.bootstrap(epoch=2, dataset_pred_length=2) == CurriculumUpdate(
        pred_length=3
    )


def test_the_epoch_budget_of_a_plugin_curriculum_is_the_sum_of_its_epochs(
    ramp: dict[str, object],
) -> None:
    config = ramp_config([2, 5], [3, 4])
    loop = TrainingLoopConfig(curriculum=config)

    assert train_budget(loop) == (7, config)
    assert present(loop.curriculum).type == TAG


def test_register_curriculum_refuses_what_the_page_says_it_refuses(
    ramp: dict[str, object],
) -> None:
    class Other(Curriculum):
        def __init__(
            self, config: CurriculumConfig, *, logger: NeurdeProcessLog
        ) -> None:
            del config, logger

        @property
        def pred_length(self) -> int:
            return 1

        def state_dict(self) -> dict[str, Any]:
            return {}

        def load_state_dict(self, state: Any) -> None:  # noqa: ANN401
            del state

        def bootstrap(self, *, epoch: int, dataset_pred_length: int) -> None:
            del epoch, dataset_pred_length

        def on_epoch_end(
            self, *, epoch: int, valid_loss: float | None, valid_loader_pred_length: int
        ) -> None:
            del epoch, valid_loss, valid_loader_pred_length

    class NotACurriculum:
        pass

    with pytest.raises(ValueError, match=TAG):
        register_curriculum(TAG)(Other)
    with pytest.raises(TypeError, match="Curriculum"):
        register_curriculum("not_a_curriculum_guide")(NotACurriculum)  # ty: ignore[invalid-argument-type]
    assert CURRICULUM_REGISTRY[TAG] is ramp["RampCurriculum"]
    assert "not_a_curriculum_guide" not in CURRICULUM_REGISTRY


def test_the_plugin_leaves_no_trace_once_it_is_taken_away() -> None:
    with registered_plugin():
        assert TAG in CURRICULUM_REGISTRY

    assert TAG not in CURRICULUM_REGISTRY
    with pytest.raises(ValueError, match="Unknown curriculum type 'ramp'"):
        build_curriculum(ramp_config([2, 5]), logger=LOGGER)


@pytest.fixture
def guide_backend() -> Iterator[None]:
    """A backend of this test: registered by name, with classes that never load."""
    register_rollout_backend(
        "guide_backend",
        suffixes=(".guide",),
        grouped_writer=(__name__, "Missing"),
        paired_writer=(__name__, "Missing"),
        recording=(__name__, "Missing"),
    )
    try:
        yield
    finally:
        ROLLOUT_BACKEND_REGISTRY.pop("guide_backend", None)


@pytest.mark.usefixtures("guide_backend")
def test_a_plugin_backend_validates_in_the_io_block_and_has_no_flat_writer(
    tmp_path: Path,
) -> None:
    assert IOConfig(backend="guide_backend").backend == "guide_backend"
    with pytest.raises(ValueError, match="no flat array writer"):
        write_flat_array_file(
            tmp_path / "a.guide", {"a": np.zeros(2)}, backend="guide_backend"
        )


@pytest.mark.usefixtures("guide_backend")
def test_the_reader_infers_two_backends_and_refuses_the_suffix_of_a_plugin() -> None:
    with pytest.raises(ValueError, match="Cannot infer rollout read backend"):
        GroupedRolloutReader("out.guide")


@pytest.mark.usefixtures("guide_backend")
def test_the_reader_and_coarse_graining_refuse_a_plugin_backend_by_name(
    tmp_path: Path,
) -> None:
    refusal = (
        "cannot read the rollout backend 'guide_backend': "
        "Neurde reads hdf5 and adios2 files only"
    )
    source = tmp_path / "rollout.h5"
    source.touch()

    with pytest.raises(ValueError, match=refusal):
        GroupedRolloutReader(tmp_path / "out.guide", backend="guide_backend")
    with pytest.raises(ValueError, match=refusal):
        open_rollout_file(tmp_path / "out.guide", backend="guide_backend")
    with pytest.raises(ValueError, match=r"io\.backend='guide_backend'"):
        CoarseGrainConfig(
            input_file=source,
            output_dir=tmp_path / "out",
            tier_layout="flat",
            io=IOConfig(backend="guide_backend"),
        )


def test_the_brick_of_a_run_with_the_decomposition_off_is_a_copy() -> None:
    process = runtime_api.single_process_config(device="cpu")
    layout = runtime_api.build_domain_decomposition([8, 4], process)
    field = np.arange(32.0).reshape(8, 4)

    brick = runtime_api.redistribute_to_lbm_brick(
        field, (slice(0, 8), slice(0, 4)), layout
    )

    assert brick is not field
    assert np.array_equal(brick, field)


@pytest.mark.parametrize(
    ("suffixes", "message"),
    [
        ((), "needs file suffixes"),
        (("guide",), "needs file suffixes"),
        ((".GUIDE",), "needs file suffixes"),
        ((".bp",), r"\.bp"),
    ],
)
def test_register_rollout_backend_refuses_what_the_page_says_it_refuses(
    suffixes: tuple[str, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        register_rollout_backend(
            "refused_guide_backend",
            suffixes=suffixes,
            grouped_writer=(__name__, "Missing"),
            paired_writer=(__name__, "Missing"),
            recording=(__name__, "Missing"),
        )

    assert "refused_guide_backend" not in ROLLOUT_BACKEND_REGISTRY


@pytest.mark.usefixtures("guide_backend")
def test_a_name_with_another_registration_is_refused() -> None:
    with pytest.raises(ValueError, match="guide_backend"):
        register_rollout_backend(
            "guide_backend",
            suffixes=(".other",),
            grouped_writer=(__name__, "Missing"),
            paired_writer=(__name__, "Missing"),
            recording=(__name__, "Missing"),
        )
