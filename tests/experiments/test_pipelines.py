# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Every paper directory's ``pipeline.yaml`` against the code: each point of each stage
composes, and what a stage reads is what an earlier stage writes.

The Entropic learned closure pipeline's structure is pinned on top: the stages and their
points, the grids of each case, the seeds, the chain of grids of the solver, and the
forecast horizons that fit each grid. So is the Neural Equilibria pipeline's: its
problems, what each model trains on and with, and the forecasts that fit the steps of
each dataset.
"""

from __future__ import annotations

from functools import cache
from math import floor
from pathlib import Path

import pytest
from neurde.campaigns.common.launchers import TrialRunner
from neurde.campaigns.grid.manifest import GridManifest, PlannedPoint
from neurde.campaigns.grid.plan import plan_pipeline
from neurde.campaigns.grid.schema import GridConfig, PipelineConfig, load_pipeline
from neurde.config.components.learned_closure import LearnedClosure, MLPMethodConfig
from neurde.config.components.solver import SurrogateSolverConfig
from neurde.config.components.surrogate import FNOSurrogateModelConfig
from neurde.config.components.training import TrainerTrainConfig
from neurde.config.run_models import NeurdeRunConfig
from neurde.config.task_models import (
    TrainSolverTaskConfig,
    TrainTaskConfig,
    rollout_dataset,
)
from neurde.runtime.hydra.compose import compose_run_config
from tests.support.assertions import narrow, present
from tests.support.cases import solver_config_of, train_task

REPO = Path(__file__).resolve().parents[2]
PIPELINES = sorted((REPO / "experiments").glob("*/pipeline.yaml"))
RE = "case.physics.parameters.reynolds"
GRID = "case.discretization.spatial.grid"
STEPS = "case.discretization.temporal.grid"
TIMES = "task.eval.forecast.times"
READS_DATASETS = {
    "coarse_grain",
    "train_collision",
    "train_solver",
    "train_surrogate",
    "eval_solver",
    "eval_solver",
}


@cache
def _planned(path: Path) -> tuple[PipelineConfig, dict[str, GridManifest]]:
    config = load_pipeline(path)
    return config, plan_pipeline(config)


def _stage(config: PipelineConfig, name: str) -> GridConfig:
    return next(stage for stage in config.stages if stage.name == name)


def _simulation_key(directory: str) -> str:
    """``group/case/identity_key`` of a simulation directory."""
    return "/".join(Path(directory).parts[-3:])


def _read_by(
    config: PipelineConfig, stage: GridConfig, point: PlannedPoint
) -> str | None:
    """The dataset a point's run reads, from the composed run (without the weights it is
    given, which do not exist before the stages before it have run)."""
    runner = TrialRunner(stage)
    params = {
        **point.params,
        **(
            {"paths.preprocessing_dir": point.preprocessing_dir}
            if point.preprocessing_dir
            else {}
        ),
    }
    run_cfg = compose_run_config(runner.hydra_overrides(params, trial_id=point.id))
    if stage.task == "coarse_grain":
        return _simulation_key(point.simulation_dir) if point.simulation_dir else None
    for waited in point.after:
        if waited.dataset_path:
            return _simulation_key(str(Path(waited.dataset_path).parents[2]))
    dataset = rollout_dataset(run_cfg.task)
    return None if dataset is None else dataset.simulation


@pytest.mark.parametrize("path", PIPELINES, ids=lambda p: p.parent.name)
def test_every_point_of_every_stage_composes_and_waits_on_what_exists(
    path: Path,
) -> None:
    config, manifests = _planned(path)

    assert list(manifests) == [stage.name for stage in config.stages]
    for stage in config.stages:
        assert manifests[stage.name].points
        for entry in stage.after:
            assert entry.chain is not None or entry.stage in manifests


@pytest.mark.parametrize("path", PIPELINES, ids=lambda p: p.parent.name)
def test_what_a_stage_reads_is_a_dataset_an_earlier_stage_writes(path: Path) -> None:
    config, manifests = _planned(path)
    written = {
        _simulation_key(point.simulation_dir)
        for stage in config.stages
        if stage.task == "simulate"
        for point in manifests[stage.name].points
        if point.simulation_dir
    }

    for stage in config.stages:
        if stage.task not in READS_DATASETS:
            continue
        seen = set()
        for point in manifests[stage.name].points:
            shape = tuple(
                value for key, value in point.params.items() if key != "launch.seed"
            )
            if str(shape) in seen:
                continue
            seen.add(str(shape))
            assert _read_by(config, stage, point) in written, (stage.name, point.params)


ENTROPIC = REPO / "experiments/entropic_learned_closure/pipeline.yaml"


def _points(name: str) -> list[PlannedPoint]:
    return _planned(ENTROPIC)[1][name].points


def test_the_entropic_pipeline_has_the_stages_and_points_of_the_paper() -> None:
    sizes = {name: len(m.points) for name, m in _planned(ENTROPIC)[1].items()}

    assert sizes == {
        "reference": 3,
        "alpha_data": 3,
        "coarse_grain": 15,
        "stabilizer": 3 * 4,
        "solver": 15 * 4,
        "eval": 15 * 4,
        "elbm": 12,
        "fno": 1,
        "fno_eval": 1,
    }


def test_each_case_runs_the_grids_the_paper_trains_it_on() -> None:
    tiers: dict[str, list[int]] = {}
    for point in _points("coarse_grain"):
        label = f"{point.params['case'].split('/')[0]}-{point.params[RE]}"
        tiers.setdefault(label, []).append(point.params["data_tier"])

    assert tiers == {
        "doubly_periodic-50000": [256, 128, 64, 32, 16],
        "doubly_periodic-100000": [384, 256, 128, 64, 32, 16],
        "taylor_green_vortex-50000": [128, 64, 32, 16],
    }


def test_the_stabilizer_model_is_pretrained_where_the_elbm_runs_acoustically_scaled() -> (
    None
):
    for point in _points("alpha_data"):
        (nx, _) = point.params[GRID]
        assert point.params[STEPS] * 512 == 20000 * nx


def test_the_stabilizer_pretraining_reads_the_dataset_of_its_alpha_grid() -> None:
    alpha = {p.id: p for p in _points("alpha_data")}

    for point in _points("stabilizer"):
        [waited] = point.after
        assert waited.stage == "alpha_data"
        assert alpha[waited.point].params[GRID] == point.params[GRID]


def test_four_seeds_train_each_model_and_the_paper_seeds_are_among_them() -> None:
    seeds = {p.params["launch.seed"] for p in _points("solver")}

    assert len(seeds) == 4
    assert {2025, 576268} <= seeds


LADDERS = {
    ("doubly_periodic", 50000): [256, 128, 64, 32, 16],
    ("doubly_periodic", 100000): [384, 256, 128, 64, 32, 16],
    ("taylor_green_vortex", 50000): [128, 64, 32, 16],
}


def test_a_solver_grid_starts_from_the_grid_before_and_the_first_from_the_stabilizer_model() -> (
    None
):
    solver = _points("solver")
    by_id = {p.id: p for p in solver}

    for point in solver:
        ladder = LADDERS[point.params["case"].split("/")[0], point.params[RE]]
        position = ladder.index(point.params["data_tier"])
        links = {w.link: w for w in point.after if w.link}
        if position == 0:
            assert set(links) == {"weights.stabilizer"}
            assert links["weights.stabilizer"].stage == "stabilizer"
            continue
        assert set(links) == {"weights.solver"}
        before = by_id[links["weights.solver"].point]
        assert before.params["data_tier"] == ladder[position - 1]
        for key in ("case", RE, "launch.seed"):
            assert before.params[key] == point.params[key]


def test_a_solver_waits_for_the_tier_it_reads_and_its_stabilizer_model_has_its_seed() -> (
    None
):
    coarse = {p.id: p for p in _points("coarse_grain")}
    stabilizer = {p.id: p for p in _points("stabilizer")}

    for point in _points("solver"):
        [tier] = [w for w in point.after if w.stage == "coarse_grain"]
        assert coarse[tier.point].params["data_tier"] == point.params["data_tier"]
        for waited in (w for w in point.after if w.stage == "stabilizer"):
            assert (
                stabilizer[waited.point].params["launch.seed"]
                == point.params["launch.seed"]
            )


def test_every_evaluation_starts_from_the_solver_of_its_grid_and_seed() -> None:
    solver = {p.id: p for p in _points("solver")}

    for point in _points("eval"):
        [waited] = point.after
        assert (waited.stage, waited.link) == ("solver", "weights.solver")
        before = solver[waited.point]
        for key in ("case", RE, "data_tier", "launch.seed"):
            assert before.params[key] == point.params[key]


def test_the_forecasts_of_a_grid_fit_in_the_steps_the_grid_holds() -> None:
    for name in ("eval", "elbm", "fno_eval"):
        for point in _points(name):
            tier = point.params["data_tier"]
            steps = 20000 * tier // 512
            first, second = point.params[TIMES]
            assert first["start"] == [0]
            assert second["start"] == [steps // 2]
            for forecast in (first, second):
                assert max(forecast["pred_lengths"]) <= steps - forecast["start"][0] - 1
                assert max(forecast["pred_lengths"]) >= steps - forecast["start"][0] - 2


def test_the_reference_is_recorded_whole_and_compressed() -> None:
    config = _planned(ENTROPIC)[0]
    reference = _stage(config, "reference")

    assert "io=hdf5_async_compression" in reference.fixed_overrides
    assert f"{GRID}=[512,512]" in reference.fixed_overrides
    assert f"{STEPS}=20000" in reference.fixed_overrides
    # The equilibria are as large as the populations: the stabilizer rebuilds the ELBM's.
    assert "io.record_equilibria=false" in reference.fixed_overrides
    assert not any("save_every_n" in item for item in reference.fixed_overrides)


def test_the_solver_trains_as_the_paper_states() -> None:
    config, manifests = _planned(ENTROPIC)
    stage = _stage(config, "solver")
    point = manifests["solver"].points[0]
    runner = TrialRunner(stage)

    run_cfg = compose_run_config(
        runner.hydra_overrides(point.params, trial_id=point.id)
    )

    assert isinstance(run_cfg.task, TrainSolverTaskConfig)
    train = train_task(run_cfg).train
    clipping = train.gradient_clipping
    assert clipping is not None
    assert train.loop.curriculum is not None
    curriculum = train.loop.curriculum
    assert train.dataset.batch_size == 32
    assert train.dataset.data_split == [0.5, 0.2, 0.3]
    assert (train.optimizer.type, train.optimizer.lr, train.optimizer.weight_decay) == (
        "AdamW",
        5.0e-4,
        1.0e-4,
    )
    assert train.scheduler.warmup_steps == 1000
    assert (clipping.enabled, clipping.z_thresh, clipping.max_grad_norm) == (
        True,
        2.5,
        1.0,
    )
    assert curriculum.pred_lengths == [
        1,
        2,
        3,
        5,
        7,
        10,
        17,
        25,
        37,
        50,
        75,
        100,
        250,
        500,
        1000,
        1500,
        2000,
    ]
    assert sum(curriculum.N_epochs) == 80
    assert curriculum.N_epochs[-1] == 0
    assert curriculum.patience == 3
    assert (train.dataset.n_targets, train.dataset.temporal_sampling) == (
        16,
        "logarithmic",
    )
    assert train.loss is not None
    huber = train.loss["huber_loss"].envelope
    assert (huber.scale, huber.variable_scales) == (10, [1.0, 1.0, 5.0])
    assert train.loss["thermo_second_law"].envelope.scale == 10
    assert train.loss["second_law_equality"].envelope.scale == 1.0e4
    assert "mse" not in train.loss
    assert train.dataset.target_mesoscopic == []
    assert run_cfg.runtime_logging.every_n == 250
    assert (run_cfg.precision.dtype, run_cfg.precision.amp_enabled) == (
        "torch.float64",
        False,
    )
    assert run_cfg.model is not None
    assert run_cfg.model.stabilizer is not None
    assert run_cfg.model.stabilizer.type == "paper_entropy_root_deq"


NEURAL = REPO / "experiments/neural_equilibria/pipeline.yaml"
NEURAL_STEPS = {
    "sod/subsonic": 5000,
    "sod/transonic": 5000,
    "flow_around_objects/cylinder": 1000,
}


CYLINDER_STAGES = {
    "learned_closure": "learned_closure_cylinder",
    "learned_closure_eval": "learned_closure_cylinder_eval",
}
"""The cylinder's own stages: its rollout training is the paper's fixed horizon, the
shock tubes' the authors' growing one, and a stage's points state the same keys."""


def _neural_run(stage: str, case: str) -> NeurdeRunConfig:
    """The composed run of ``stage`` on ``case`` (the cylinder's stage where it has its
    own)."""
    if case == "flow_around_objects/cylinder":
        stage = CYLINDER_STAGES.get(stage, stage)
    config, manifests = _planned(NEURAL)
    point = next(p for p in manifests[stage].points if p.params["case"] == case)
    runner = TrialRunner(_stage(config, stage))
    return compose_run_config(runner.hydra_overrides(point.params, trial_id=point.id))


def _neural_train(stage: str, case: str) -> TrainerTrainConfig:
    """What the training stage ``stage`` trains with on ``case``."""
    task = _neural_run(stage, case).task
    assert isinstance(task, TrainTaskConfig)
    return task.train


def test_the_neural_equilibria_pipeline_has_the_stages_and_points_of_the_paper() -> (
    None
):
    sizes = {name: len(m.points) for name, m in _planned(NEURAL)[1].items()}

    assert sizes == {
        "data": 3,
        "pretrain": 3,
        "learned_closure": 2,
        "learned_closure_cylinder": 1,
        "learned_closure_eval": 2,
        "learned_closure_cylinder_eval": 1,
        "numerical": 3,
        "corbetta_static": 3,
        "corbetta": 3,
        "corbetta_eval": 3,
        "fno": 12,
        "fno_eval": 12,
    }


def test_the_networks_of_the_closure_are_as_wide_as_the_paper_gives_each_problem() -> (
    None
):
    for stage in ("pretrain", "learned_closure", "learned_closure_eval"):
        for case, width in (
            ("sod/subsonic", 32),
            ("sod/transonic", 64),
            ("flow_around_objects/cylinder", 32),
        ):
            run_cfg = _neural_run(stage, case)
            assert run_cfg.model is not None
            assert run_cfg.model.equilibrium_closure is not None
            closure = run_cfg.model.equilibrium_closure["G"]
            assert isinstance(closure, LearnedClosure)
            method = closure.method
            assert isinstance(method, MLPMethodConfig)
            assert method.coeff_layers == [-1] + [width] * 4
            assert method.basis_layers == [2] + [width] * 4


def test_the_total_variation_term_trains_the_shock_tubes_of_learned_closure_and_the_transonic_corbetta() -> (
    None
):
    for stage, monitored_by_case in (
        (
            "learned_closure",
            {
                "sod/subsonic": False,
                "sod/transonic": False,
                "flow_around_objects/cylinder": True,
            },
        ),
        (
            "corbetta",
            {
                "sod/subsonic": True,
                "sod/transonic": False,
                "flow_around_objects/cylinder": True,
            },
        ),
    ):
        for case, monitored in monitored_by_case.items():
            loss = _neural_train(stage, case).loss
            assert loss is not None
            term = loss["total_variation_diminishing"]
            assert term.envelope.monitor_only is monitored, (stage, case)
            # The recipe's 0.1 is a mean over the 3001 cells of a shock tube and does
            # nothing there: a term that trains must carry the scale that worked.
            assert term.envelope.scale == (0.1 if monitored else 1.0e8), (stage, case)


def test_a_schedule_halves_the_rate_every_hundred_epochs_of_its_stage() -> None:
    for stage, window, cases in (
        ("pretrain", 1, tuple(NEURAL_STEPS)),
        ("corbetta_static", 1, tuple(NEURAL_STEPS)),
        ("learned_closure", 25, ("flow_around_objects/cylinder",)),
        ("corbetta", 25, tuple(NEURAL_STEPS)),
    ):
        for case in cases:
            steps = NEURAL_STEPS[case]
            train = _neural_train(stage, case)
            assert train.dataset.data_split is not None
            assert train.dataset.batch_size is not None
            kept = round(train.dataset.data_split[0] * steps)
            # A rollout of `window` steps leaves `kept - window` starting points; the loader of a
            # training split drops its last incomplete batch.
            batches = floor(
                (kept - window if window > 1 else kept) / train.dataset.batch_size
            )
            assert train.scheduler.type == "StepLR"
            assert train.scheduler.gamma == 0.5
            assert train.scheduler.step_size == 100 * batches, (stage, case)


# What the authors' Sod `train.yaml` files (2025-11-28 to 2026-06-29) trained the closure with,
# per case: the horizons, the epochs of each (the last takes the rest of the budget), the
# patience, and the one-cycle schedule's peak, start share and divisors.
SOD_CURRICULA = {
    "sod/subsonic": (
        [50, 100, 250, 500, 1000, 1500, 2000, 2000, 600],
        25,
        (3.0e-6, 0.3, 25, 1000),
    ),
    "sod/transonic": (
        [25, 50, 75, 150, 300, 400, 750, 1000, 3250],
        5,
        (1.0e-4, 0.5, 10, 1000),
    ),
}


@pytest.mark.parametrize("case", SOD_CURRICULA)
def test_the_shock_tubes_train_through_the_growing_horizon_of_the_authors(
    case: str,
) -> None:
    epochs, patience, (peak, start, div, final) = SOD_CURRICULA[case]
    train = _neural_train("learned_closure", case)

    curriculum = present(train.loop.curriculum)
    assert curriculum.pred_lengths == [1, 2, 3, 5, 7, 10, 15, 20, 30]
    assert curriculum.N_epochs == epochs
    assert curriculum.patience == patience
    assert train.dataset.batch_size == 32
    scheduler = train.scheduler
    assert scheduler.type == "OneCycleLR"
    assert (
        train.optimizer.lr,
        scheduler.pct_start,
        scheduler.div_factor,
        scheduler.final_div_factor,
    ) == (peak, start, div, final)


def test_the_cylinder_trains_through_the_paper_s_fixed_horizon() -> None:
    curriculum = present(
        _neural_train("learned_closure", "flow_around_objects/cylinder").loop.curriculum
    )
    assert (curriculum.pred_lengths, curriculum.N_epochs) == ([25], [100])


def test_a_rollout_starts_from_the_static_stage_of_its_own_model() -> None:
    config, manifests = _planned(NEURAL)
    for stage, before, link in (
        ("learned_closure", "pretrain", "weights.G"),
        ("learned_closure_cylinder", "pretrain", "weights.G"),
        ("corbetta", "corbetta_static", "weights.solver"),
    ):
        for point in manifests[stage].points:
            waited = {w.stage: w for w in point.after}
            earlier = next(
                p for p in manifests[before].points if p.id == waited[before].point
            )
            assert waited[before].link == link
            assert earlier.params["case"] == point.params["case"]
            if (
                stage == "learned_closure"
            ):  # the shock tubes' own curricula, pinned above
                continue
            train = _neural_train(stage, point.params["case"])
            assert train.optimizer.lr == 1.0e-4
            assert train.loop.curriculum is not None
            curriculum = train.loop.curriculum
            assert (curriculum.pred_lengths, curriculum.N_epochs) == ([25], [100])


def test_the_corbetta_collision_is_scored_on_the_populations_and_has_no_stabilizer() -> (
    None
):
    for stage in ("corbetta_static", "corbetta", "corbetta_eval"):
        run_cfg = _neural_run(stage, "sod/transonic")
        assert run_cfg.model is not None
        assert run_cfg.model.collision is not None
        assert sorted(run_cfg.model.collision) == ["F", "G"]
        assert run_cfg.case.collision is not None
        assert run_cfg.case.collision.stabilizer is None
    assert _neural_train("corbetta", "sod/transonic").dataset.target_dists == ["F", "G"]
    assert _neural_train("corbetta_static", "sod/transonic").dataset.batch_size == 8


def test_the_polynomial_baseline_is_the_extended_closure_on_the_data_of_the_run() -> (
    None
):
    config, manifests = _planned(NEURAL)
    written = {
        _simulation_key(p.simulation_dir)
        for p in manifests["data"].points
        if p.simulation_dir
    }
    for point in manifests["numerical"].points:
        run_cfg = _neural_run("numerical", point.params["case"])
        closures = run_cfg.case.equilibrium_closure
        assert closures is not None
        assert (closures["F"].type, closures["G"].type) == ("extended", "extended")
        assert _read_by(config, _stage(config, "numerical"), point) in written


def test_the_fno_grid_is_the_paper_s_and_trains_as_it_does() -> None:
    config, manifests = _planned(NEURAL)
    grid = {
        (
            str(p.params["surrogate.n_modes"]),
            p.params["surrogate.hidden_channels"],
            p.params["surrogate.n_layers"],
        )
        for p in manifests["fno"].points
    }
    assert grid == {
        (str(modes), width, layers)
        for modes in ([128, 3], [256, 3], [512, 3])
        for width in (128, 256)
        for layers in (4, 8)
    }
    point = manifests["fno"].points[0]
    run_cfg = compose_run_config(
        TrialRunner(_stage(config, "fno")).hydra_overrides(
            point.params, trial_id=point.id
        )
    )
    assert isinstance(run_cfg.task, TrainTaskConfig)
    train = train_task(run_cfg).train
    assert (train.optimizer.type, train.optimizer.lr, train.optimizer.weight_decay) == (
        "AdamW",
        1.0e-3,
        1.0e-4,
    )
    assert train.loop.epochs is not None
    assert (
        train.dataset.batch_size,
        train.loop.patience,
        train.loop.epochs,
    ) == (4, 100, 500)
    assert (
        train.gradient_clipping is not None
        and train.gradient_clipping.max_grad_norm == 1.0
    )
    assert train.scheduler.type == "OneCycleLR"
    model = narrow(
        solver_config_of(run_cfg, SurrogateSolverConfig).model, FNOSurrogateModelConfig
    )
    assert model.type == "fno"
    assert (model.n_modes, model.hidden_channels, model.n_layers) == (
        point.params["surrogate.n_modes"],
        point.params["surrogate.hidden_channels"],
        point.params["surrogate.n_layers"],
    )
    assert (model.bc_mode, model.channels) == ("reflect", 4)


def test_the_forecasts_fit_the_steps_of_the_dataset_they_read() -> None:
    for name in (
        "learned_closure_eval",
        "learned_closure_cylinder_eval",
        "numerical",
        "corbetta_eval",
    ):
        for point in _planned(NEURAL)[1][name].points:
            steps = NEURAL_STEPS[point.params["case"]]
            for forecast in point.params[TIMES]:
                assert forecast["start"][0] + max(forecast["pred_lengths"]) <= steps - 1
    for point in _planned(NEURAL)[1]["fno_eval"].points:
        (forecast,) = point.params[TIMES]
        assert forecast["start"][0] + max(forecast["pred_lengths"]) <= 4999
