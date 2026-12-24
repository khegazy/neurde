# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/runtime/hydra/task_recipe.py`: the train / eval recipe a task assembles from the
case's groups: its dataloader, its loss, and the synthetic pretraining dataset.

The dataloader is compared with the shipped preset the task loads (or the group the case
selects), the loss with the group the case carries (``case.loss_<task>``), not with
literals of the YAML.
"""

from __future__ import annotations

from typing import Any

import pytest
import yaml
from neurde.config.collisions.common.base_collision import NumericCollision
from neurde.config.components.metric_terms import WeightedMseParams
from neurde.config.project import Project
from neurde.config.task_models import TrainComponentTaskConfig
from neurde.fields.variables.names import viscous_time_key
from neurde.runtime.hydra.task_recipe import derived_field_keys
from neurde.solver.lbm.collisions import collision_class
from tests.support.assertions import narrow, present
from tests.support.cases import (
    compose_case,
    compose_case_cfg,
    compose_synthetic_learned_closure,
    eval_task,
    learned_closure,
    train_loss,
    train_task,
)
from tests.support.solvers import learned_entropic_overrides

CYLINDER = "flow_around_objects/cylinder"
TGV = "taylor_green_vortex/Re-50k_Ma-1en1"
DOUBLY_PERIODIC = "doubly_periodic/shear_layer"


@pytest.mark.parametrize(
    ("case", "population", "target"),
    [
        ("acoustic/mvp", "F", ["Feq"]),
        (CYLINDER, "G", ["Geq"]),
        ("sod/subsonic", "G", ["Geq"]),
    ],
)
def test_train_learned_closure_targets_the_equilibrium_of_its_distribution(
    case: str, population: str, target: list[str]
) -> None:
    run_cfg = compose_case(
        case, [f"task.population={population}"], task="train_closure"
    )
    assert narrow(run_cfg.task, TrainComponentTaskConfig).population == population
    assert train_task(run_cfg).train.dataset.target_dists == target


# ------------------------------------- dataloader recipes ------------------------------------- #


def shipped_dataloader(preset: str) -> dict[str, Any]:
    return yaml.safe_load(
        (Project.current().configs / "dataloader" / f"{preset}.yaml").read_text()
    )


@pytest.mark.parametrize(
    ("case", "task", "overrides", "preset"),
    [
        pytest.param(
            CYLINDER,
            "train_closure",
            ["task.population=G"],
            "learned_closure_neurde",
            id="train_closure",
        ),
        pytest.param(CYLINDER, "train_solver", [], "solver_neurde", id="train_solver"),
        pytest.param(
            TGV, "train_collision", [], "collision_neurde", id="train_collision"
        ),
        pytest.param(CYLINDER, "eval_solver", [], "eval_neurde", id="eval_solver"),
    ],
)
def test_a_task_loads_its_dataloader_preset_unless_the_case_selects_one(
    case: str, task: str, overrides: list[str], preset: str
) -> None:
    run_cfg = compose_case(case, overrides, task=task)
    dataset = (
        eval_task(run_cfg).eval
        if task.startswith("eval")
        else train_task(run_cfg).train
    ).dataset
    group = shipped_dataloader(preset)
    assert present(dataset).is_temporal == group["is_temporal"]
    assert present(dataset).batch_size == group["batch_size"]
    assert present(dataset).shuffle == group["shuffle"]


def test_the_synthetic_recipe_replaces_the_rollout_dataset() -> None:
    case = "flow_around_objects/cylinder_synthetic_pretrain"
    rollout = train_task(compose_case(case, task="train_closure")).train.dataset
    synthetic = compose_case(case, ["recipe=synthetic"], task="train_closure")
    assert rollout.data_type is None
    assert train_task(synthetic).train.dataset.data_type == "synthetic_equilibrium"


@pytest.mark.parametrize(
    ("case", "input_dists", "target_dists"),
    [
        ("acoustic/mvp", ["F"], ["Feq"]),
        ("mhd/orszag_tang_vortex", ["F", "Gmag"], ["Feq", "Gmageq"]),
        (TGV, ["F"], ["Feq"]),
        (CYLINDER, ["F", "G"], ["Geq"]),
    ],
)
def test_the_physics_and_the_model_fix_the_populations_a_case_does_not_author(
    case: str, input_dists: list[str], target_dists: list[str]
) -> None:
    """The physics' populations are the inputs; the equilibria of the closures the model
    learns are the targets (the cylinder learns `G` and the case writes nothing)."""
    dataset = train_task(compose_case(case, task="train_solver")).train.dataset
    assert dataset.input_dists == input_dists
    assert dataset.target_dists == target_dists
    assert dataset.input_observables == dataset.target_observables == "all"


@pytest.mark.parametrize(
    ("task", "overrides", "target_dists"),
    [
        pytest.param("train_solver", [], ["F", "G"], id="both"),
        pytest.param(
            "train_solver",
            ["model.collision.populations=[G]"],
            ["G"],
            id="the energy population",
        ),
        pytest.param("eval_solver", [], ["F", "G"], id="eval"),
        pytest.param(
            "train_solver",
            [
                "model=learned_closure_mlp_g",
                "+collision@model.collision=learned/corbetta",
                "+model.collision.populations=[G]",
                "model.collision.hidden=[8]",
            ],
            ["Geq", "G"],
            id="a closure's equilibrium too",
        ),
    ],
)
def test_a_solver_run_scores_the_populations_whose_collision_the_model_learns(
    task: str, overrides: list[str], target_dists: list[str]
) -> None:
    """The closure fixes a population's equilibrium and the collision what departs from
    it, so a learned collision is scored on the population itself."""
    run_cfg = compose_case(
        "sod/subsonic",
        [
            "model=corbetta",
            "collision@case.collision=bgk/bgk",
            "~case.collision.scales",
            *overrides,
        ],
        task=task,
    )
    dataset = (
        eval_task(run_cfg).eval
        if task.startswith("eval")
        else train_task(run_cfg).train
    ).dataset
    assert present(dataset).target_dists == target_dists
    loss = train_loss(run_cfg) if task == "train_solver" else None
    if loss is not None:
        assert loss["mse"].envelope.observables == target_dists


@pytest.mark.parametrize(
    ("case", "model", "task", "scored"),
    [
        pytest.param(TGV, "entropic_deq", "train_solver", True, id="taylor-green"),
        pytest.param(DOUBLY_PERIODIC, "entropic_deq", "train_solver", True, id="dp"),
        pytest.param(TGV, "entropic_deq", "eval_solver", True, id="eval"),
        pytest.param(
            CYLINDER, "learned_closure_mlp_g", "train_solver", False, id="closure"
        ),
        pytest.param(
            "testing/minimal_entropic",
            "entropic_mlp",
            "train_solver",
            True,
            id="a case with no flow tags has one mse, on the scale",
        ),
        pytest.param(
            "acoustic/mvp",
            "entropic_mlp",
            "train_solver",
            False,
            id="no scale was recorded: the case's own collision is none",
        ),
    ],
)
def test_a_solver_run_holds_a_learned_collision_model_to_the_recorded_scale(
    case: str, model: str, task: str, scored: bool
) -> None:
    """Whatever the case, a solver run whose model learns the collision is scored on
    the scale its numeric collision recorded; a closure-only model is not."""
    run_cfg = compose_case(case, [f"model={model}"], task=task)
    section = (
        train_task(run_cfg).train if task == "train_solver" else eval_task(run_cfg).eval
    )
    assert (present(section.dataset).target_mesoscopic == ["entropic_scale"]) == scored
    if task == "train_solver" and scored:
        assert train_loss(run_cfg)["mse"].envelope.mesoscopic == ["entropic_scale"]


def test_a_closure_task_is_scored_on_the_equilibrium_of_the_distribution_it_trains() -> (
    None
):
    for population, expected in (("F", ["Feq"]), ("Gmag", ["Gmageq"])):
        run_cfg = compose_case(
            "mhd/orszag_tang_vortex",
            [f"task.population={population}"],
            task="train_closure",
        )
        assert train_task(run_cfg).train.dataset.target_dists == expected


@pytest.mark.parametrize(
    ("case", "task", "masked"),
    [
        (CYLINDER, "train_closure", True),
        (CYLINDER, "train_solver", False),
        (TGV, "train_collision", False),
    ],
)
def test_a_component_task_on_a_case_with_obstacles_counts_the_fluid_cells_only(
    case: str, task: str, masked: bool
) -> None:
    """A component has no solver, so the dataset gives the loss the fluid cells."""
    overrides = ["task.population=G"] if task == "train_closure" else []
    dataset = train_task(compose_case(case, overrides, task=task)).train.dataset
    assert (dataset.target_obstacles == ["fluid_mask"]) == masked


def test_a_closure_task_refuses_a_distribution_the_model_does_not_learn() -> None:
    with pytest.raises(ValueError, match="does not learn"):
        compose_case(CYLINDER, ["task.population=F"], task="train_closure")


def test_a_collision_task_scores_the_entropic_scale_and_reads_what_its_model_reads() -> (
    None
):
    """No target but the scale; the populations are the model's declared ones, with the
    `Feq` that a `neq` calculator reads."""
    plain = train_task(compose_case(TGV, task="train_collision")).train.dataset
    assert plain.target_mesoscopic == ["entropic_scale"]
    assert plain.target_dists == plain.target_observables == []
    assert plain.input_dists == ["F"]
    fneq = train_task(
        compose_case(
            DOUBLY_PERIODIC, ["model=entropic_deq_fneq"], task="train_collision"
        )
    ).train.dataset
    assert fneq.input_dists == ["F", "Feq"]


@pytest.mark.parametrize(
    ("threshold", "populations"),
    [
        (
            {"variable": "F", "calculator": {"type": "neq", "variations": ["L2"]}},
            ["F", "Feq"],
        ),
        ({"variable": "density"}, ["F"]),
    ],
    ids=["neq_of_F", "observable"],
)
def test_a_collision_task_loads_the_populations_its_filter_reads(
    threshold: dict[str, object], populations: list[str]
) -> None:
    """A filter that reads ``Feq`` through ``neq`` loads it, though the model's inputs
    are ``F`` alone; a filter on an observable loads no population (decision 17 of the
    filter plan)."""
    overrides = learned_entropic_overrides(
        "mlp",
        layer_widths=[-1, 8, 1],
        filter={"type": "threshold", "cutoff": 1e-3, **threshold},
    )
    dataset = train_task(
        compose_case(TGV, list(overrides), task="train_collision")
    ).train.dataset
    assert dataset.input_dists == populations
    # A filter may compare ``time_scale``, which the viscous time gives.
    assert dataset.input_mesoscopic == [viscous_time_key("F")]


def test_a_kbc_collision_task_loads_what_its_cells_outside_the_filter_read() -> None:
    """With a filter the cells outside take the closed-form ``gamma``, which reads the
    split of the departure and the time scale: ``Feq`` and the viscous time load."""
    kbc = ("collision@case.collision=kbc/numeric/closed_form", "model=kbc_mlp")
    plain = train_task(
        compose_case("testing/minimal_weakly", list(kbc), task="train_collision")
    ).train.dataset
    filtered = train_task(
        compose_case(
            "testing/minimal_weakly",
            [
                *kbc,
                "+model.collision.filter={type: threshold, variable: density, "
                "cutoff: 1.0}",
            ],
            task="train_collision",
        )
    ).train.dataset

    assert plain.input_dists == ["F"]
    assert plain.input_mesoscopic == []
    assert filtered.input_dists == ["F", "Feq"]
    assert filtered.input_mesoscopic == [viscous_time_key("F")]


def test_a_collision_task_on_an_obstacle_case_loads_the_run_mask() -> None:
    """The collision reads ``fluid_mask`` as its run mask, and an evaluation masks its
    metrics to the fluid cells with it."""
    trained = train_task(compose_case(CYLINDER, task="train_collision")).train.dataset
    scored = present(
        eval_task(compose_case(CYLINDER, task="eval_collision")).eval.dataset
    )

    assert trained.input_obstacles == ["fluid_mask"]
    assert scored.input_obstacles == ["fluid_mask"]


@pytest.mark.parametrize("model", ["entropic_deq", "entropic_deq_mlp"])
def test_a_collision_model_that_solves_the_entropy_balance_gets_the_equilibrium(
    model: str,
) -> None:
    """The balance reads `Feq` of its first population from each batch, though the
    model's features are `F` alone."""
    dataset = train_task(
        compose_case(DOUBLY_PERIODIC, [f"model={model}"], task="train_collision")
    ).train.dataset
    assert dataset.input_dists == ["F", "Feq"]


def test_the_forecast_reads_the_eval_dataset_unless_it_names_its_own_keys() -> None:
    """``forecast.dataset`` overlays ``eval.dataset``: a case that has no field keys of
    its own for it needs none, and the eval dataset carries the case's."""
    eval_cfg = eval_task(
        compose_case(CYLINDER, ["model=learned_closure_mlp_g"], task="eval_solver")
    ).eval
    assert present(eval_cfg.forecast).dataset is None
    assert present(eval_cfg.dataset).input_dists == ["F", "G"]
    assert present(eval_cfg.dataset).target_dists == ["Geq"]


SURROGATE = ("solver=surrogate",)


@pytest.mark.parametrize(
    ("case", "overrides", "populations"),
    [
        ("testing/minimal_compressible", ["surrogate=fno"], []),
        (
            "testing/minimal_compressible",
            ["surrogate=block_cnn", "++surrogate.dists=[F]"],
            ["F"],
        ),
        ("sod/default", ["surrogate=fno"], []),
    ],
    ids=["macroscopic-on-lbm", "populations-on-lbm", "macroscopic-on-finite-volume"],
)
def test_a_surrogate_reads_and_predicts_the_populations_its_model_names(
    case: str, overrides: list[str], populations: list[str]
) -> None:
    """The dataset keys follow the model and not the velocity set of the physics, so a
    macroscopic surrogate trains on the rollout of a solver that records no
    population."""
    dataset = train_task(
        compose_case(case, [*SURROGATE, *overrides], task="train_surrogate")
    ).train.dataset

    assert dataset.input_dists == populations
    assert dataset.target_dists == populations
    assert dataset.input_observables == "all"


def test_a_finite_volume_case_has_no_populations_to_derive() -> None:
    cfg = compose_case_cfg("sod/default", task="eval_solver")
    assert derived_field_keys(cfg) == {}


@pytest.mark.parametrize(
    ("task", "overrides", "epochs"),
    [
        ("train_collision", [], 300),
        ("train_collision", ["recipe=smoke"], 1),
        ("train_closure", ["recipe=smoke"], 1),
    ],
)
def test_a_task_trains_for_the_length_its_recipe_says(
    task: str, overrides: list[str], epochs: int
) -> None:
    run_cfg = compose_case(TGV, overrides, task=task)
    assert train_task(run_cfg).train.loop.epochs == epochs


def _recipes() -> list[tuple[str, str]]:
    return [
        (task, path.stem)
        for task in ("train_closure", "train_solver", "train_collision")
        for path in sorted((Project.current().configs / "task" / task).glob("*.yaml"))
    ]


@pytest.mark.parametrize(("task", "recipe"), _recipes())
def test_every_recipe_of_a_task_trains_on_a_loss(task: str, recipe: str) -> None:
    """A recipe that only states its loop would leave the run with no loss at all: the
    others build on the task's default."""
    models = {
        "train_closure": "learned_closure_mlp_g",
        "train_solver": "learned_closure_mlp_g",
        "train_collision": "entropic_deq",
    }
    case = TGV if task == "train_collision" else CYLINDER
    run_cfg = compose_case(
        case, [f"model={models[task]}", f"recipe={recipe}"], task=task
    )
    assert train_loss(run_cfg)


def test_the_ipta_recipe_supervises_a_sparse_subset_of_a_long_horizon() -> None:
    """IPTA is the default solver recipe with the gradient taken at 16 targets, spaced
    logarithmically; its curriculum and loss are the default's."""
    default = compose_case(
        CYLINDER, ["model=learned_closure_mlp_g"], task="train_solver"
    )
    ipta = compose_case(
        CYLINDER, ["model=learned_closure_mlp_g", "recipe=ipta"], task="train_solver"
    )

    assert (
        train_task(default).train.dataset.n_targets,
        train_task(default).train.dataset.temporal_sampling,
    ) == (
        None,
        "logarithmic",
    )
    assert (
        train_task(ipta).train.dataset.n_targets,
        train_task(ipta).train.dataset.temporal_sampling,
    ) == (
        16,
        "logarithmic",
    )
    assert train_task(ipta).train.loop == train_task(default).train.loop
    assert train_loss(ipta) == train_loss(default)


@pytest.mark.parametrize(
    "model",
    ["entropic_deq_fneq", "entropic_paper_entropy_root_deq"],
)
def test_a_model_that_solves_the_entropy_balance_is_trained_by_the_weighted_mse(
    model: str,
) -> None:
    run_cfg = compose_case(TGV, [f"model={model}"], task="train_collision")

    assert "weighted_mse" in train_loss(run_cfg)
    assert "jac_reg" in train_loss(run_cfg)
    assert "relative_mse" not in train_loss(run_cfg)
    assert "mse" not in train_loss(run_cfg)


def test_the_paper_model_is_trained_by_the_papers_loss_and_the_others_by_the_normalized_one() -> (
    None
):
    def weighted(model: str) -> tuple[float, bool]:
        run_cfg = compose_case(TGV, [f"model={model}"], task="train_collision")
        term = present(train_loss(run_cfg))["weighted_mse"]
        assert isinstance(term.params, WeightedMseParams)
        assert term.params.w_non_bgk == 1.0e5
        return term.envelope.scale, term.params.normalize_by_target_rms

    assert weighted("entropic_paper_entropy_root_deq") == (1.0, False)
    assert weighted("entropic_deq_fneq") == (1.0e-5, True)


def test_a_recipe_gives_the_solver_its_curriculum() -> None:
    horizons = lambda *overrides: (  # noqa: E731
        present(
            train_task(
                compose_case(CYLINDER, list(overrides), task="train_solver")
            ).train.loop.curriculum
        ).pred_lengths
    )
    assert horizons() == [1, 5, 10, 25, 50, 100]
    assert horizons("recipe=smoke") == [1]
    assert horizons("recipe=long")[-1] == 2500


def test_a_leaf_on_the_command_line_beats_the_recipe() -> None:
    run_cfg = compose_case(
        TGV,
        ["recipe=smoke", "task.train.loop.max_steps=25"],
        task="train_collision",
    )
    assert train_task(run_cfg).train.loop.max_steps == 25
    assert train_task(run_cfg).train.loop.epochs == 1


def test_the_solver_dataloader_predicts_the_pred_length_of_its_group() -> None:
    dataset = train_task(compose_case(CYLINDER, task="train_solver")).train.dataset
    assert dataset.pred_length == shipped_dataloader("solver_neurde")["pred_length"]


def test_the_learned_closure_dataloader_trains_on_equilibria_alone() -> None:
    run_cfg = compose_case(CYLINDER, ["task.population=G"], task="train_closure")
    assert train_task(run_cfg).train.dataset.target_dists == ["Geq"]
    assert train_task(run_cfg).train.dataset.target_observables == []


# ----------------------------------------- loss recipes ----------------------------------------- #


def test_the_learned_closure_loss_aims_at_the_equilibrium_of_its_distribution() -> None:
    run_cfg = compose_case(CYLINDER, ["task.population=G"], task="train_closure")
    loss = train_loss(run_cfg)
    assert "total_variation_diminishing" not in loss
    assert present(loss)["mse"].envelope.observables == ["Geq"]


@pytest.mark.parametrize(
    ("case", "task", "terms"),
    [
        (CYLINDER, "train_solver", {"mse", "total_variation_diminishing"}),
        ("acoustic/mvp", "train_solver", {"mse"}),
        ("mhd/orszag_tang_vortex", "train_solver", {"mse", "l1"}),
        (
            TGV,
            "train_solver",
            {
                "huber_loss",
                "relative_spectral_error",
                "thermo_second_law",
            },
        ),
        (DOUBLY_PERIODIC, "train_solver", {"huber_loss", "thermo_second_law"}),
    ],
)
def test_the_loss_is_the_terms_of_the_recipe_that_apply_to_the_case(
    case: str, task: str, terms: set[str]
) -> None:
    """The physics, the case's features, its collision and what its dataset supervises
    choose among the recipe's terms; the case names none of them."""
    loss = train_loss(compose_case(case, task=task))
    assert terms <= set(loss)
    assert ("total_variation_diminishing" in loss) == (case == CYLINDER)


@pytest.mark.parametrize(
    ("model", "terms", "absent"),
    [
        ("entropic_deq", {"weighted_mse", "jac_reg"}, set()),
        ("entropic_mlp", {"mse"}, {"weighted_mse", "jac_reg"}),
    ],
)
def test_the_collision_loss_follows_the_model_that_is_trained(
    model: str, terms: set[str], absent: set[str]
) -> None:
    """The DEQ family adds the weighted and Jacobian terms; any model has the mse."""
    loss = train_loss(compose_case(TGV, [f"model={model}"], task="train_collision"))
    assert terms <= set(loss)
    assert not absent & set(loss)


def test_a_term_of_the_recipe_is_tuned_by_its_name_on_the_command_line() -> None:
    loss = train_loss(
        compose_case(
            CYLINDER,
            ["task.train.loss.total_variation_diminishing.scale=0.5"],
            task="train_solver",
        )
    )
    assert present(loss)["total_variation_diminishing"].envelope.scale == 0.5


def test_a_term_named_by_its_metric_patches_the_one_that_applies() -> None:
    """The sweeps tune `task.train.loss.mse.variable_scales` on a case that scores `mse`
    through a recipe term of another key."""
    loss = train_loss(
        compose_case(
            "mhd/orszag_tang_vortex",
            ["task.train.loss.mse.variable_scales=[1.0,1.0,0.5]"],
            task="train_solver",
        )
    )
    assert present(loss)["mse"].envelope.variable_scales == [1.0, 1.0, 0.5]
    assert present(loss)["mse"].envelope.observables == [
        "density",
        "velocity",
        "magnetic_field",
    ]


def test_a_shock_case_is_scored_on_the_populations_its_dataset_targets() -> None:
    loss = train_loss(compose_case(CYLINDER, task="train_solver"))
    assert present(loss)["mse"].envelope.observables == ["Geq"]


# ----------------------------------- the collision evaluation ---------------------------------- #


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param([], id="entropic"),
        pytest.param(["collision@case.collision=kbc/numeric/closed_form"], id="kbc"),
        pytest.param(
            ["collision@case.collision=entropic/numeric/piecewise"], id="piecewise"
        ),
        pytest.param(["model=entropic_deq"], id="learned"),
    ],
)
def test_the_collision_eval_scores_what_its_collision_records_at_the_recipes_snapshots(
    overrides: list[str],
) -> None:
    """
    The variables compared are those that the class of the evaluated collision
    declares recorded.

    A numeric one also reads the recorded viscous time, its relaxation time when it runs
    alone.
    """
    run_cfg = compose_case(DOUBLY_PERIODIC, overrides, task="eval_collision")
    collision = present(run_cfg.collision)
    recorded = [
        spec.name
        for spec in collision_class(collision).variables(2)
        if spec.partition == "mesoscopic" and spec.record
    ]
    dataset = present(eval_task(run_cfg).eval.dataset)
    evaluate = present(eval_task(run_cfg).eval.evaluate)

    assert "entropic_scale" in recorded
    assert present(evaluate.times)[:2] == [500, 1000]
    assert dataset.target_mesoscopic == evaluate.mesoscopic == recorded
    numeric = isinstance(collision, NumericCollision)
    assert dataset.input_mesoscopic == (["viscous_time_F"] if numeric else [])


def test_the_variables_a_collision_eval_compares_on_the_command_line_win() -> None:
    run_cfg = compose_case(
        DOUBLY_PERIODIC,
        [
            "collision@case.collision=entropic/numeric/piecewise",
            "task.eval.dataset.target_mesoscopic=[stability_eps]",
        ],
        task="eval_collision",
    )
    assert present(eval_task(run_cfg).eval.dataset).target_mesoscopic == [
        "stability_eps"
    ]
    assert present(eval_task(run_cfg).eval.evaluate).mesoscopic == ["stability_eps"]

    run_cfg = compose_case(
        DOUBLY_PERIODIC,
        ["task.eval.evaluate.mesoscopic=[momentum_time_scale]"],
        task="eval_collision",
    )
    assert present(eval_task(run_cfg).eval.evaluate).mesoscopic == [
        "momentum_time_scale"
    ]


def test_the_eval_collision_dataset_reads_what_the_collision_model_reads() -> None:
    run_cfg = compose_case(DOUBLY_PERIODIC, task="eval_collision")
    assert present(eval_task(run_cfg).eval.dataset).input_dists == ["F", "Feq"]


def test_an_evaluate_dataset_key_on_the_command_line_overrides_the_collision_keys() -> (
    None
):
    run_cfg = compose_case(
        DOUBLY_PERIODIC,
        ["task.eval.evaluate.dataset.input_dists=[F]", "task.eval.evaluate.times=[7]"],
        task="eval_collision",
    )
    assert present(eval_task(run_cfg).eval.evaluate).times == [7]
    assert present(present(eval_task(run_cfg).eval.evaluate).dataset).input_dists == [
        "F"
    ]


def test_a_collision_eval_has_no_solver_forecast_to_run() -> None:
    """A collision rolls nothing out: the case's forecast block (times, diagnostics
    of a solver rollout) is not part of its eval."""
    assert (
        eval_task(compose_case(DOUBLY_PERIODIC, task="eval_collision")).eval.forecast
        is None
    )
    assert present(
        eval_task(compose_case(DOUBLY_PERIODIC, task="eval_solver")).eval.forecast
    ).times


@pytest.mark.parametrize("task", ["eval_solver", "train_solver"])
def test_a_forecast_or_sampling_group_choice_is_the_cases(task: str) -> None:
    """`forecast=` and `sampling=` on the command line choose the case's own, and the
    case does not keep them once they have gone into the recipe."""
    run_cfg = compose_case(CYLINDER, ["forecast=short"], task=task)
    default = compose_case(CYLINDER, task=task)
    if task == "eval_solver":
        assert (
            present(eval_task(run_cfg).eval.forecast).times
            != present(eval_task(default).eval.forecast).times
        )
    assert (
        compose_case_cfg(CYLINDER, ["forecast=short"], task=task).case.get("forecast")
        is None
    )
    del run_cfg


def test_a_dataset_override_beats_the_sampling_profile_per_key() -> None:
    case = "flow_around_objects/cylinder_synthetic_pretrain"
    base = ["recipe=synthetic", "task.population=G"]
    profile = train_task(compose_case(case, base, task="train_closure")).train.dataset
    override = train_task(
        compose_case(
            case,
            [*base, "task.train.dataset.sampling.density.low=0.1"],
            task="train_closure",
        )
    ).train.dataset
    assert present(profile.sampling)["density"]["low"] != 0.1
    assert present(override.sampling)["density"]["low"] == 0.1
    assert (
        present(override.sampling)["temperature"]
        == present(profile.sampling)["temperature"]
    )


def test_a_sampling_profile_chooses_how_the_synthetic_stream_is_drawn() -> None:
    mesoscopic = train_task(
        compose_case(
            "mhd/orszag_tang_vortex_synthetic_pretrain",
            ["sampling=mhd_meso", "recipe=synthetic", "task.population=F"],
            task="train_closure",
        )
    ).train.dataset
    assert mesoscopic.generation_mode == "mesoscopic"
    assert mesoscopic.input_dists == ["F", "Gmag"]


SHOCK_FLOW = ["density_rms_fluctuation", "speed_max", "kinetic_energy"]
VORTEX_DYNAMICS = [
    "kinetic_energy",
    "enstrophy",
    "palinstrophy",
    "divergence_vorticity_ratio",
]


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        pytest.param(CYLINDER, SHOCK_FLOW, id="a compressible gas with shocks"),
        pytest.param(TGV, VORTEX_DYNAMICS, id="turbulence"),
        pytest.param(
            "flow_around_objects/cylinder_acoustic",
            VORTEX_DYNAMICS,
            id="the wake of an obstacle in a weakly compressible gas, which has shocks too",
        ),
        pytest.param("acoustic/mvp", [], id="nothing the case says its flow has"),
    ],
)
def test_the_diagnostics_of_a_forecast_are_the_recipe_terms_that_apply(
    case: str, expected: list[str]
) -> None:
    """The physics and the case's features choose among the eval recipe's diagnostics,
    and a weakly compressible case with shocks and a wake is not given the compressible-
    gas list."""
    run_cfg = compose_case(case, task="eval_solver")
    assert present(eval_task(run_cfg).eval.forecast).diagnostics == expected


def test_a_diagnostics_list_on_the_command_line_beats_the_recipe() -> None:
    run_cfg = compose_case(
        CYLINDER,
        ["task.eval.forecast.diagnostics=[speed_max]"],
        task="eval_solver",
    )
    assert present(eval_task(run_cfg).eval.forecast).diagnostics == ["speed_max"]


def test_a_case_with_no_forecast_gets_no_diagnostics() -> None:
    run_cfg = compose_case("testing/finite_volume_raw_sod", task="eval_solver")
    assert eval_task(run_cfg).eval.forecast is None


@pytest.mark.parametrize("task", ["train_collision", "eval_collision"])
def test_the_collision_tasks_skip_the_early_frames_the_collision_loader_skips(
    task: str,
) -> None:
    """The eval recipe states the same `min_time_index` as the collision loader."""
    run_cfg = compose_case(DOUBLY_PERIODIC, task=task)
    dataset = (
        train_task(run_cfg).train.dataset
        if task == "train_collision"
        else eval_task(run_cfg).eval.dataset
    )
    preset = yaml.safe_load(
        (Project.current().configs / "dataloader" / "collision_neurde.yaml").read_text()
    )
    assert present(dataset).min_time_index == preset["min_time_index"]


# --------------------------------------- synthetic pretraining --------------------------------------- #


@pytest.mark.parametrize(
    "case",
    ["mhd/orszag_tang_vortex", "mhd/orszag_tang_vortex_synthetic_pretrain"],
    ids=["cli_overrides", "shipped_pretrain_case"],
)
def test_a_synthetic_pretrain_run_trains_on_sampled_equilibria_with_no_rollout(
    case: str,
) -> None:
    run_cfg = (
        compose_synthetic_learned_closure()
        if case == "mhd/orszag_tang_vortex"
        else compose_case(
            case, ["recipe=synthetic", "task.population=F"], task="train_closure"
        )
    )
    dataset = train_task(run_cfg).train.dataset
    assert dataset.data_type == "synthetic_equilibrium"
    assert dataset.simulation is None
    assert dataset.model_discretization is None
    assert dataset.generation_mode == "macroscopic"
    assert dataset.target_dists == ["Feq"]
    assert present(learned_closure(run_cfg, "F").reference_equilibrium).type == "mhd_f"


def test_an_eval_with_no_model_builds_the_simulate_physics_stack() -> None:
    """An ``eval`` with no model keeps the numeric simulate equilibrium closures, not
    the train deploy stack."""
    run_cfg = compose_case(CYLINDER, task="eval_solver")

    assert run_cfg.task.name == "eval"
    assert eval_task(run_cfg).eval is not None
    # The cylinder's train_closure learns G; equilibrium_closure keeps numeric equilibria.
    for config in (run_cfg.equilibrium_closures or {}).values():
        assert config.type != "learned_equilibrium"


# ------------------------------------------ monitors ------------------------------------------ #

SCALE_MONITORS = {"mean", "std", "min", "max"}


def _monitors(loss: dict[str, Any]) -> set[str]:
    return {name for name, term in loss.items() if term.envelope.monitor_only}


@pytest.mark.parametrize("recipe", ["default", "thermo"])
def test_a_collision_run_watches_the_scale_it_predicts_without_optimizing_it(
    recipe: str,
) -> None:
    """A scale that collapses to one value has no spread: the monitors are reported
    beside the loss and never summed into it."""
    loss = train_loss(compose_case(TGV, [f"recipe={recipe}"], task="train_collision"))
    assert SCALE_MONITORS <= _monitors(loss)
    assert all(
        present(loss)[name].envelope.mesoscopic == ["entropic_scale"]
        for name in SCALE_MONITORS
    )


def test_the_collision_regularizer_is_reported_by_the_thermodynamic_recipe() -> None:
    loss = train_loss(compose_case(TGV, ["recipe=thermo"], task="train_collision"))
    assert "penalize_entropic_scale" in _monitors(loss)
    assert "penalize_entropic_scale" not in train_loss(
        compose_case(TGV, task="train_collision")
    )


def test_the_thermodynamic_collision_recipe_loads_the_equilibrium_its_terms_read() -> (
    None
):
    """The mirror entropy and the scale regularizer read ``Feq`` from the batch, which
    an MLP on ``F`` does not ask for: the task loads it when the loss holds them."""
    thermo = compose_case(TGV, ["recipe=thermo"], task="train_collision")
    default = compose_case(TGV, task="train_collision")

    assert present(train_task(thermo).train.dataset).input_dists == ["F", "Feq"]
    assert present(train_task(default).train.dataset).input_dists == ["F"]


@pytest.mark.parametrize("recipe", ["default", "thermo"])
@pytest.mark.parametrize("model", ["entropic_mlp", "entropic_deq"])
def test_the_collision_recipes_hold_no_term_of_the_collision_of_a_solver(
    model: str, recipe: str
) -> None:
    """The H-theorem reads ``F_collided``, which only a solver prediction holds."""
    run_cfg = compose_case(
        TGV, [f"recipe={recipe}", f"model={model}"], task="train_collision"
    )

    assert "thermo_second_law" not in train_loss(run_cfg)


@pytest.mark.parametrize(
    ("case", "model", "watched"),
    [
        (CYLINDER, "learned_closure_mlp_g", False),
        (TGV, "entropic_deq", True),
    ],
)
def test_a_solver_run_watches_the_scale_only_when_its_model_learns_one(
    case: str, model: str, watched: bool
) -> None:
    run_cfg = compose_case(case, [f"model={model}"], task="train_solver")
    assert (SCALE_MONITORS <= _monitors(train_loss(run_cfg))) is watched


def test_the_divergence_of_b_is_reported_where_the_case_records_it() -> None:
    """The case's ``magnetic_divergence`` feature selects the term; the command line
    makes it a penalty, which is how the sweep tunes it."""
    loss = train_loss(compose_case("mhd/orszag_tang_vortex_test", task="train_solver"))
    assert present(loss)["mean_squared"].envelope.monitor_only
    assert present(loss)["mean_squared"].envelope.observables == ["divergence_b"]
    assert "mean_squared" not in train_loss(
        compose_case("mhd/orszag_tang_vortex", task="train_solver")
    )
    penalty = train_loss(
        compose_case(
            "mhd/orszag_tang_vortex_test",
            [
                "task.train.loss.mean_squared.monitor_only=false",
                "task.train.loss.mean_squared.scale=0.01",
            ],
            task="train_solver",
        )
    )["mean_squared"].envelope
    assert (penalty.monitor_only, penalty.scale) == (False, 0.01)


def test_the_spectral_recipe_trains_a_turbulent_case_on_its_energy_spectrum() -> None:
    loss = train_loss(
        compose_case(
            TGV, ["model=learned_closure_mlp_f", "recipe=spectral"], task="train_solver"
        )
    )
    trained = set(loss) - _monitors(loss)
    assert {
        "huber_loss",
        "thermo_second_law",
        "relative_kinetic_energy",
        "shell_energy_low_k",
        "shell_energy_mid_k",
        "shell_energy_high_k_excess",
    } <= trained
    assert "relative_spectral_error" in _monitors(loss)


# ------------------------------------------ eval metrics ------------------------------------------ #


@pytest.mark.parametrize("task", ["eval_solver", "eval_solver"])
def test_a_solver_eval_scores_one_step_errors_of_every_field(task: str) -> None:
    """One sample per batch."""
    block = eval_task(compose_case(CYLINDER, task=task)).eval.training_eval
    assert block is not None
    assert (present(block.dataset).pred_length, present(block.dataset).batch_size) == (
        1,
        1,
    )
    assert {
        name: term.envelope.observables
        for name, term in present(block.evaluation).items()
    } == {
        "mse": "all",
        "l1": "all",
    }


def test_a_collision_eval_has_no_one_step_metrics_block() -> None:
    assert (
        eval_task(compose_case(TGV, task="eval_collision")).eval.training_eval is None
    )
