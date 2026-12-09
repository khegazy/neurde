# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The page ``docs/api/evaluation.qmd`` says what its cells and its recipes do.

The cells run as in ``test_tutorial_cells``. The plugin recipe, the analysis recipe and
the verification recipe of the page are static blocks, so the test takes each block out
of the page text and runs it. The plugin block runs with the clean-up that a plugin test
needs: a metric term left in the registry would stay for the rest of the session. The
verification block runs in a project that the test writes, because it loads
``simulations/<group>/verify.py``.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch
from neurde.api.evaluation import (
    DIAGNOSTIC_NAMES,
    METRIC_TERM_REGISTRY,
    ComponentEvalConfig,
    EmptyParams,
    EvalEnvelope,
    EvalTerm,
    LossEnvelope,
    LossTerm,
    MetricParams,
    Metrics,
    PhysicsBuckets,
    SupervisedSample,
    SupervisionSpec,
    VerificationReport,
    forecast_scores,
    load_verify,
    metric_term_registration,
    parse_eval_map,
    parse_loss_map,
    register_metric_term,
    run_case_verify,
)
from neurde.api.initialization import Verifier
from pydantic import ValidationError
from tests.contracts.test_tutorial_cells import API_GUIDES, run_cells
from tests.support.assertions import narrow, present
from tests.support.rollout_files import written_rollout

PAGE = API_GUIDES / "evaluation.qmd"
TERMS = ("quantile_error", "median_error")


def block(tag: str) -> str:
    """The code of the static block of the page whose first line is ``# <tag>``."""
    pattern = re.compile(
        rf"^```python\n(# {re.escape(tag)}\n.*?)^```", re.DOTALL | re.MULTILINE
    )
    found = pattern.findall(PAGE.read_text())
    assert len(found) == 1, f"the page holds exactly one block '{tag}'"
    return found[0]


def run_block(tag: str, namespace: dict[str, object]) -> dict[str, object]:
    """Run a static block of the page and return its namespace."""
    source = compile(block(tag), f"api-evaluation {tag}", "exec", dont_inherit=True)
    exec(source, namespace)  # noqa: S102
    return namespace


@contextmanager
def registered_plugin() -> Generator[dict[str, object]]:
    """Run the plugin block, and take what it registered away after."""
    try:
        yield run_block("plugin: metric", {"__name__": "plugin_metric"})
    finally:
        for name in TERMS:
            METRIC_TERM_REGISTRY.pop(name, None)


@pytest.fixture(scope="module")
def page() -> dict[str, object]:
    """The namespace that the cells of the page leave."""
    return run_cells(PAGE.read_text(), PAGE.stem)


@pytest.fixture
def plugin() -> Iterator[dict[str, object]]:
    """The plugin of the page, registered for one test."""
    with registered_plugin() as namespace:
        yield namespace


@pytest.fixture(scope="module")
def periodic_rollout(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 16 x 16 Taylor-Green vortex rollout of three frames, as a simulation writes."""
    return written_rollout(
        "taylor_green_vortex/Re-50k_Ma-1en1",
        "case.discretization.spatial.grid=[16,16]",
        tmp_path=tmp_path_factory.mktemp("evaluation_guide"),
        steps=3,
    )


def scored(preds: dict[str, Any], targets: dict[str, Any]) -> SupervisedSample:
    """A sample whose predictions and targets are the flat observables given."""
    return SupervisedSample.from_buckets(
        input_dists={},
        input_mesoscopic={},
        input_observables={},
        target_dists={},
        target_mesoscopic={},
        target_observables=targets,
        units="lattice",
        preds_observables=preds,
    )


def _metrics(raw: dict[str, Any]) -> Metrics:
    return Metrics(
        present(parse_loss_map(raw)),
        N_spatial_dims=2,
        is_temporal=True,
        device=torch.device("cpu"),
    )


def test_the_eval_block_of_the_page_holds_the_terms_it_prints(
    page: dict[str, object],
) -> None:
    config = narrow(page["config"], ComponentEvalConfig)
    evaluation = present(config.evaluation)
    band = evaluation["shell_energy_high_k"].params
    registration = metric_term_registration("shell_energy_high_k")

    assert sorted(evaluation) == ["mse", "shell_energy_high_k"]
    assert isinstance(evaluation["mse"], EvalTerm)
    assert isinstance(evaluation["mse"].params, EmptyParams)
    assert evaluation["mse"].envelope.observables == ["density", "velocity"]
    assert isinstance(band, registration.params)
    assert (getattr(band, "min_shell"), getattr(band, "max_shell")) == (22, 24)  # noqa: B009
    assert registration.default_params == {"min_shell": 22}
    assert registration is METRIC_TERM_REGISTRY["shell_energy_high_k"]
    assert config.training_eval is None
    assert config.evaluate is None
    assert present(present(config.forecast).times)[0].pred_lengths == [1, 10, 100]


def test_an_eval_block_dumps_to_the_form_that_loads_it_again(
    page: dict[str, object],
) -> None:
    config = narrow(page["config"], ComponentEvalConfig)

    reloaded = ComponentEvalConfig.model_validate_json(config.model_dump_json())

    assert reloaded == config
    term = present(reloaded.evaluation)["shell_energy_high_k"]
    assert term.envelope.observables == ["velocity"]


def test_a_loss_term_dumps_its_envelope_and_its_params(
    page: dict[str, object],
) -> None:
    loss = narrow(page["loss"], LossTerm)
    huber = METRIC_TERM_REGISTRY["huber_loss"].params()

    assert loss.authored() == {
        "observables": ["density"],
        "scale": 0.5,
        "monitor_only": False,
        "enabled": True,
        "every_n_steps": 10,
        "on_validation": True,
        "params": json.loads(huber.model_dump_json()),
    }
    assert loss == LossTerm(
        envelope=LossEnvelope(observables=["density"], scale=0.5, every_n_steps=10),
        params=huber,
    )


def test_the_refusals_of_the_page_are_the_ones_it_prints(
    page: dict[str, object],
) -> None:
    refusals = cast(dict[str, Callable[[], object]], page["refusals"])
    messages: dict[str, str] = {}
    for name, build in refusals.items():
        with pytest.raises(ValidationError) as caught:
            build()
        messages[name] = caught.value.errors()[0]["msg"]

    assert messages["unknown term"].startswith(
        "Value error, Unknown metric term 'nope'"
    )
    assert messages["params key"] == "Extra inputs are not permitted"
    assert messages["scale on an eval term"] == "Extra inputs are not permitted"
    assert messages["window without horizons"] == "Field required"
    assert messages["stride of 0"] == "Input should be greater than or equal to 1"
    assert messages["cadence of 0"] == "Input should be greater than or equal to 1"


def test_a_second_kernel_under_a_built_in_name_leaves_the_registry_as_it_was() -> None:
    before = dict(METRIC_TERM_REGISTRY)

    with pytest.raises(ValueError, match="Metric term 'mse' is already registered"):
        register_metric_term("mse")(
            lambda metrics, pred, target, batch=None, model=None, *, params: pred
        )

    assert METRIC_TERM_REGISTRY == before


def test_the_velocity_error_is_the_relative_l2_error_of_the_fields(
    page: dict[str, object],
) -> None:
    reference = cast(np.ndarray, page["reference"])
    smoothed = cast(np.ndarray, page["smoothed"])
    error = cast(torch.Tensor, page["error"])

    scores = forecast_scores(smoothed, reference)

    assert scores.velocity_error == pytest.approx(float(error), rel=1e-9)
    assert scores == page["scores"]


def test_a_field_that_lost_its_small_scales_scores_below_the_best_value(
    page: dict[str, object],
) -> None:
    scores = page["scores"]

    assert getattr(scores, "vorticity_correlation") < 1.0  # noqa: B009
    assert getattr(scores, "high_k_ratio") < 1.0  # noqa: B009
    assert getattr(scores, "palinstrophy_ratio") < 1.0  # noqa: B009
    assert getattr(scores, "spectrum_rmse") > 0.0  # noqa: B009


def test_the_reference_scores_the_best_value_of_every_kind(
    page: dict[str, object],
) -> None:
    perfect = page["perfect"]

    assert getattr(perfect, "velocity_error") == 0.0  # noqa: B009
    assert getattr(perfect, "vorticity_correlation") == pytest.approx(1.0)  # noqa: B009
    assert getattr(perfect, "high_k_ratio") == pytest.approx(1.0)  # noqa: B009
    assert getattr(perfect, "palinstrophy_ratio") == pytest.approx(1.0)  # noqa: B009


def test_a_common_factor_on_both_fields_leaves_every_score_unchanged(
    page: dict[str, object],
) -> None:
    reference = cast(np.ndarray, page["reference"])
    smoothed = cast(np.ndarray, page["smoothed"])
    scores = cast(Any, page["scores"])

    scaled = forecast_scores(3.0 * smoothed, 3.0 * reference)

    for name in (
        "velocity_error",
        "vorticity_correlation",
        "vorticity_error",
        "spectrum_rmse",
        "high_k_ratio",
        "palinstrophy_ratio",
    ):
        assert getattr(scaled, name) == pytest.approx(getattr(scores, name), rel=1e-9)


def test_the_hook_of_the_page_scores_the_state_against_the_exact_wave(
    page: dict[str, object],
) -> None:
    hook = narrow(page["verify_exact_wave"], Verifier)
    artifacts = cast(dict[str, Any], page["artifacts"])
    report = cast(dict[str, Any], page["report"])
    density = cast(torch.Tensor, artifacts["observables"]["density"])
    exact = cast(Callable[[int], torch.Tensor], page["exact"])

    assert hook.cases == ("exact_wave",)
    assert report["passed"] is True
    assert report["gates"] == {"density_l2": 1e-2}
    assert report["metrics"]["density_l2"] == pytest.approx(
        float(torch.norm(density - exact(16)) / torch.norm(exact(16))), rel=1e-9
    )
    assert report["protocol"] == "hold_analytic"
    assert cast(dict[str, Any], page["tight"])["passed"] is False


def test_a_gate_below_the_error_fails_the_hook(page: dict[str, object]) -> None:
    hook = cast(Any, narrow(page["verify_exact_wave"], Verifier))
    artifacts = cast(Any, page["artifacts"])

    tight = hook(None, {"gates": {"density_l2": 1e-4}}, dim=1, artifacts=artifacts)
    loose = hook(None, {"gates": {"density_l2": 1e-2}}, dim=1, artifacts=artifacts)

    assert isinstance(tight, dict)
    assert isinstance(loose, dict)
    assert tight["passed"] is False
    assert loose["passed"] is True
    assert tight["metrics"] == loose["metrics"]


def test_the_analysis_block_writes_the_outputs_that_the_page_names(
    periodic_rollout: Path, tmp_path: Path
) -> None:
    namespace = run_block(
        "analysis: periodic flow",
        {
            "__name__": "analysis_periodic_flow",
            "rollout": periodic_rollout,
            "out_dir": tmp_path / "analysis",
        },
    )

    outputs = cast(dict[str, Path], namespace["outputs"])
    assert sorted(outputs) == [
        "metadata_json",
        "spectra_npz",
        "statistics_csv",
        "statistics_npz",
        "two_dimensional_cascade_spectra_npz",
    ]
    assert all(path.is_file() for path in outputs.values())
    assert sorted(np.load(outputs["spectra_npz"]).files) == ["E_0", "E_2", "k_0", "k_2"]


def test_the_analysis_block_refuses_a_rollout_that_does_not_exist(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError, match="missing.h5"):
        run_block(
            "analysis: periodic flow",
            {
                "__name__": "analysis_periodic_flow",
                "rollout": tmp_path / "missing.h5",
                "out_dir": tmp_path / "analysis",
            },
        )


def test_the_plugin_block_registers_both_names_with_one_kernel(
    plugin: dict[str, object],
) -> None:
    params = narrow(plugin["QuantileErrorParams"], type)
    kernel = plugin["quantile_error"]

    assert issubclass(params, MetricParams)
    assert metric_term_registration("quantile_error").kernel is kernel
    assert metric_term_registration("median_error").kernel is kernel
    assert metric_term_registration("quantile_error").params is params
    assert metric_term_registration("quantile_error").default_params == {
        "quantile": 0.95
    }
    assert metric_term_registration("median_error").default_params == {"quantile": 0.5}


def test_a_recipe_that_leaves_the_params_out_takes_the_defaults_of_its_name(
    plugin: dict[str, object],
) -> None:
    del plugin
    terms = present(
        parse_eval_map(
            {
                "quantile_error": {"observables": ["density"]},
                "median_error": {"observables": ["density"]},
            }
        )
    )

    assert getattr(terms["quantile_error"].params, "quantile") == 0.95  # noqa: B009
    assert getattr(terms["median_error"].params, "quantile") == 0.5  # noqa: B009


def test_a_recipe_that_states_the_params_overrides_the_default(
    plugin: dict[str, object],
) -> None:
    del plugin
    terms = present(
        parse_eval_map(
            {
                "quantile_error": {
                    "observables": ["density"],
                    "params": {"quantile": 0.5},
                }
            }
        )
    )

    assert getattr(terms["quantile_error"].params, "quantile") == 0.5  # noqa: B009


@pytest.mark.parametrize(
    "params", [{"quantile": 1.5}, {"quantile": 0.0}, {"nope": 1}], ids=str
)
def test_the_params_model_of_the_plugin_refuses_what_the_page_says(
    plugin: dict[str, object], params: dict[str, float]
) -> None:
    del plugin

    with pytest.raises(ValidationError):
        parse_eval_map(
            {"quantile_error": {"observables": ["density"], "params": params}}
        )


def test_a_loss_that_names_the_plugin_term_scores_the_quantile_of_the_error(
    plugin: dict[str, object],
) -> None:
    del plugin
    metrics = _metrics(
        {
            "quantile_error": {"observables": ["density"], "scale": 2.0},
            "median_error": {"observables": ["density"]},
        }
    )
    error = torch.arange(32, dtype=torch.float64).reshape(1, 1, 2, 4, 4) / 31.0

    total, result = metrics(
        scored({"density": error}, {"density": torch.zeros_like(error)})
    )

    assert result["quantile_error-density"].item() == pytest.approx(2.0 * 0.95)
    assert result["median_error-density"].item() == pytest.approx(0.5)
    assert total.item() == pytest.approx(2.0 * 0.95 + 0.5)


def test_the_kernel_stays_a_plain_function_that_the_decorator_returned(
    plugin: dict[str, object],
) -> None:
    kernel = cast(Callable[..., torch.Tensor], plugin["quantile_error"])
    params = cast(Callable[..., MetricParams], plugin["QuantileErrorParams"])

    value = kernel(
        None,
        torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0]),
        torch.zeros(5),
        params=params(quantile=1.0),
    )

    assert value.item() == 4.0


def test_a_second_kernel_under_a_plugin_name_is_refused(
    plugin: dict[str, object],
) -> None:
    del plugin
    with pytest.raises(ValueError, match="quantile_error"):
        register_metric_term("quantile_error", params=MetricParams)(
            lambda metrics, pred, target, batch=None, model=None, *, params: pred.sum()
        )


def test_the_plugin_leaves_no_trace_once_it_is_taken_away() -> None:
    with registered_plugin():
        assert set(TERMS) <= set(METRIC_TERM_REGISTRY)

    assert not set(TERMS) & set(METRIC_TERM_REGISTRY)
    with pytest.raises(ValueError, match="Unknown metric term 'quantile_error'"):
        metric_term_registration("quantile_error")


def test_the_registry_lists_the_plugin_names_while_the_plugin_is_registered() -> None:
    assert "median_error" not in METRIC_TERM_REGISTRY

    with registered_plugin():
        registration = metric_term_registration("median_error")
        assert "median_error" in METRIC_TERM_REGISTRY
        assert registration is METRIC_TERM_REGISTRY["median_error"]
        assert registration.default_params == {"quantile": 0.5}

    assert "median_error" not in METRIC_TERM_REGISTRY


def test_the_metrics_cell_builds_the_terms_and_the_cadence_it_prints(
    page: dict[str, object],
) -> None:
    metrics = narrow(page["metrics"], Metrics)
    parsed = cast(dict[str, EvalTerm], page["parsed"])
    loss_terms = present(cast(dict[str, LossTerm] | None, page["loss_terms"]))

    assert (
        parsed["mse"]
        == present(narrow(page["config"], ComponentEvalConfig).evaluation)["mse"]
    )
    assert isinstance(parsed["mse"].envelope, EvalEnvelope)
    assert isinstance(parsed["mse"].envelope, SupervisionSpec)
    assert isinstance(loss_terms["mse"].envelope, SupervisionSpec)
    assert loss_terms["huber_loss"].envelope.scale == 0.5
    assert metrics.metric_names == {
        "mse": ["mse-density", "mse-velocity"],
        "huber_loss": ["huber_loss-density"],
    }
    assert [metrics.is_active("mse", step) for step in (0, 5, 10)] == [
        True,
        False,
        True,
    ]
    assert metrics.is_active("mse", 5, for_training=False)


def test_a_term_that_is_already_an_object_passes_through_the_parsers(
    page: dict[str, object],
) -> None:
    loss_terms = present(cast(dict[str, LossTerm] | None, page["loss_terms"]))
    parsed = cast(dict[str, EvalTerm], page["parsed"])

    assert parse_loss_map(loss_terms) == loss_terms
    assert parse_eval_map(parsed) == parsed
    assert parse_loss_map(None) is None
    assert parse_eval_map(None) is None
    with pytest.raises(TypeError, match="loss must be a mapping"):
        parse_loss_map([1])
    with pytest.raises(TypeError, match="evaluation must be a mapping"):
        parse_eval_map([1])


def test_a_call_of_the_metrics_object_sums_the_weighted_terms_that_are_active(
    page: dict[str, object],
) -> None:
    metrics = narrow(page["metrics"], Metrics)
    error = torch.ones(1, 1, 2, 4, 4, dtype=torch.float64)
    sample = scored(
        {"density": error, "velocity": 2.0 * error},
        {"density": torch.zeros_like(error), "velocity": torch.zeros_like(error)},
    )

    total, every = metrics(sample, global_step=10)
    _, skipped = metrics(sample, global_step=5)

    assert set(every) == {"mse-density", "mse-velocity", "huber_loss-density"}
    assert set(skipped) == {"huber_loss-density"}
    assert every["mse-density"].item() == pytest.approx(1.0)
    assert every["mse-velocity"].item() == pytest.approx(4.0)
    assert total.item() == pytest.approx(sum(value.item() for value in every.values()))


def test_the_sample_cell_scores_the_squared_errors_it_prints(
    page: dict[str, object],
) -> None:
    sample = narrow(page["sample"], SupervisedSample)
    values = cast(dict[str, torch.Tensor], page["sample_values"])
    total = cast(torch.Tensor, page["sample_total"])
    scorer = narrow(page["scorer"], Metrics)

    assert set(values) == {"mse-density", "mse-velocity"}
    assert values["mse-density"].item() == pytest.approx(0.25)
    assert values["mse-velocity"].item() == pytest.approx(4.0)
    assert total.item() == pytest.approx(4.25)
    assert scorer.metric_names == {"mse": ["mse-density", "mse-velocity"]}
    assert isinstance(sample.target, PhysicsBuckets)
    assert sample.units == "lattice"
    assert sorted(sample.flat_targets()) == ["density", "velocity"]
    assert sorted(sample.flat_preds()) == ["density", "velocity"]


def test_a_sample_without_predictions_is_not_scored_and_from_buckets_builds_the_same(
    page: dict[str, object],
) -> None:
    sample = narrow(page["sample"], SupervisedSample)
    bare = narrow(page["bare"], SupervisedSample)
    built = narrow(page["built"], SupervisedSample)
    scorer = narrow(page["scorer"], Metrics)

    assert bare.preds is None
    with pytest.raises(AssertionError):
        scorer(bare)
    assert built.units == sample.units
    assert all(
        torch.equal(built.flat_preds()[name], sample.flat_preds()[name])
        for name in sample.flat_preds()
    )
    assert scorer(built)[0].item() == scorer(sample)[0].item()


def test_the_buckets_merge_in_the_order_of_the_maps_and_leave_the_scratch_out() -> None:
    first, second = torch.zeros(2), torch.ones(2)
    buckets = PhysicsBuckets(
        dists={"f": first},
        mesoscopic={"shared": first},
        observables={"shared": second},
        scratch={"deq_info": {"steps": 3}},
    )

    merged = buckets.merge()

    assert sorted(merged) == ["f", "shared"]
    assert merged["shared"] is second


def test_the_config_accepts_a_diagnostic_name_that_is_not_in_the_list() -> None:
    times = [{"start": [0], "pred_lengths": [1]}]

    config = ComponentEvalConfig.model_validate(
        {"forecast": {"times": times, "diagnostics": ["nope"]}}
    )

    assert present(config.forecast).diagnostics == ["nope"]
    assert "nope" not in DIAGNOSTIC_NAMES
    assert set(DIAGNOSTIC_NAMES[:2]) == {"kinetic_energy", "enstrophy"}


def test_the_registry_refusal_of_the_page_lists_the_names_that_are_registered() -> None:
    with pytest.raises(
        ValueError, match="Unknown metric term 'nope'; the registered"
    ) as caught:
        metric_term_registration("nope")

    assert "mse" in str(caught.value)


def test_the_normalized_report_keeps_the_keys_it_names_and_the_rest_goes_to_extra(
    page: dict[str, object],
) -> None:
    normalized = narrow(page["normalized"], VerificationReport)
    loose = narrow(page["loose"], VerificationReport)

    assert normalized.passed is True
    assert normalized.protocol == "hold_analytic"
    assert normalized.gates == {"density_l2": 1e-2}
    assert normalized.extra == {}
    assert (loose.case, loose.passed, loose.extra) == (
        "",
        False,
        {"note": "no verdict"},
    )


def test_the_loader_cell_finds_the_hooks_of_the_group_and_refuses_the_rest(
    page: dict[str, object],
) -> None:
    module = page["group_module"]
    verify_nope = cast(Callable[..., object], page["verify_nope"])

    assert Path(cast(str, getattr(module, "__file__"))).parts[-3:] == (  # noqa: B009
        "simulations",
        "ibm",
        "verify.py",
    )
    assert callable(page["verify_couette"])
    with pytest.raises(ValueError, match="registers no verifier for case 'nope'"):
        verify_nope(None, {}, dim=2, artifacts={})
    with pytest.raises(FileNotFoundError, match="simulations/nogroup has no verify.py"):
        load_verify("nogroup/nope")


def cell_source(label: str) -> str:
    """The code of the executable cell of the page that carries ``#| label``."""
    found = re.findall(
        rf"^```\{{python\}}\n(#\| label: {re.escape(label)}\n.*?)^```",
        PAGE.read_text(),
        re.DOTALL | re.MULTILINE,
    )
    assert len(found) == 1, f"the page holds exactly one cell '{label}'"
    return found[0]


@pytest.fixture
def groups(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A project whose group ``demo`` holds the hook cell as ``verify.py``."""
    root = tmp_path / "project"
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "config.yaml").write_text("{}\n")
    modules = {
        "demo": cell_source("hook"),
        "own": (
            "from neurde.api.evaluation import VerificationReport\n\n"
            "def verify(solver, cfg, *, dim, artifacts):\n"
            "    return VerificationReport(case='own_case', group='mine', passed=True)\n"
        ),
        "bad": "def verify(solver, cfg, *, dim, artifacts):\n    return 3\n",
    }
    for group, source in modules.items():
        (root / "simulations" / group).mkdir(parents=True)
        (root / "simulations" / group / "verify.py").write_text(source)
    monkeypatch.setenv("NEURDE_PROJECT", str(root))
    monkeypatch.setattr(sys, "path", list(sys.path))
    return root


def test_the_verification_block_returns_the_report_of_the_hook_of_the_group(
    groups: Path, page: dict[str, object]
) -> None:
    del groups

    namespace = run_block(
        "verification: run the hook of a case",
        {"__name__": "verification_run", "artifacts": page["artifacts"]},
    )

    report = narrow(namespace["report"], VerificationReport)
    assert (report.case, report.group, report.passed) == ("exact_wave", "demo", True)
    assert report.gates == {"density_l2": 1e-2}
    assert report.protocol == "hold_analytic"


def test_load_verify_returns_the_function_of_the_case_with_the_module_of_the_group(
    groups: Path,
) -> None:
    verify, module = load_verify("demo/exact_wave")
    solver: Any = None

    assert (
        Path(cast(str, module.__file__)).resolve()
        == (groups / "simulations" / "demo" / "verify.py").resolve()
    )
    assert callable(verify)
    with pytest.raises(ValueError, match="registers no verifier for case 'other'"):
        load_verify("demo/other")[0](solver, {}, dim=1, artifacts={})
    custom, own = load_verify("own/anything")
    assert custom is getattr(own, "verify")  # noqa: B009


def test_run_case_verify_passes_a_report_through_and_refuses_another_type(
    groups: Path,
) -> None:
    del groups
    solver: Any = None

    report = run_case_verify("own/anything", solver, {}, dim=1, artifacts={})
    with pytest.raises(TypeError, match="must return a mapping or VerificationReport"):
        run_case_verify("bad/anything", solver, {}, dim=1, artifacts={})

    assert (report.case, report.group, report.passed) == ("own_case", "mine", True)
