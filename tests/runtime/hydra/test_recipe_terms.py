# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.runtime.hydra.recipe_terms`: a recipe's terms, chosen by the run's facts."""

from __future__ import annotations

from typing import Any

import pytest
from neurde.runtime.hydra.recipe_terms import select_diagnostics, select_loss_terms

TERMS = {
    "mse_all": {"metric": "mse", "observables": "all", "unless": ["feature:shocks"]},
    "mse_shocks": {
        "metric": "mse",
        "observables": ["target_dists"],
        "when": ["feature:shocks"],
    },
    "tvd": {"metric": "total_variation_diminishing", "when": ["physics:compressible"]},
    "l2": {"any": ["stabilizer:deq", "stabilizer:native_deq"], "scale": 2.0},
}


def chosen(*facts: str) -> dict[str, dict[str, Any]]:
    return select_loss_terms(TERMS, set(facts), ["Feq", "Geq"])


def test_a_term_without_conditions_applies_to_every_run() -> None:
    assert select_loss_terms({"mse": {"observables": "all"}}, set(), []) == {
        "mse": {"observables": "all"}
    }


def test_when_needs_every_fact_and_unless_refuses_any() -> None:
    assert set(chosen()) == {"mse"}
    assert chosen()["mse"]["observables"] == "all"
    assert chosen("feature:shocks")["mse"]["observables"] == ["Feq", "Geq"]
    assert "total_variation_diminishing" not in chosen("feature:shocks")
    assert "total_variation_diminishing" in chosen("physics:compressible")


def test_any_needs_one_fact() -> None:
    assert "l2" not in chosen("stabilizer:mlp")
    assert chosen("stabilizer:native_deq")["l2"] == {"scale": 2.0}


def test_the_conditions_and_the_metric_are_not_part_of_the_term() -> None:
    for body in chosen(
        "feature:shocks", "physics:compressible", "stabilizer:deq"
    ).values():
        assert not {"when", "any", "unless", "metric"} & set(body)


def test_two_conditioned_terms_that_apply_as_one_metric_are_refused() -> None:
    both = {"a": {"metric": "mse", "when": []}, "b": {"metric": "mse", "unless": []}}
    with pytest.raises(ValueError, match="mse"):
        select_loss_terms(both, set(), [])


def test_a_term_keyed_by_its_metric_patches_the_one_that_applies() -> None:
    terms = {**TERMS, "mse": {"scale": 3.0}}
    assert select_loss_terms(terms, set(), [])["mse"] == {
        "observables": "all",
        "scale": 3.0,
    }
    assert select_loss_terms({"l1": {"scale": 3.0}}, set(), []) == {
        "l1": {"scale": 3.0}
    }


DIAGNOSTICS = {
    "gas": {
        "when": ["physics:compressible", "feature:shocks"],
        "functions": ["a", "b"],
    },
    "vortices": {
        "any": ["feature:turbulence", "feature:wake"],
        "functions": ["b", "c"],
    },
}


def test_a_diagnostic_is_listed_when_its_term_applies_and_once() -> None:
    assert select_diagnostics(
        DIAGNOSTICS, {"physics:compressible", "feature:shocks"}
    ) == [
        "a",
        "b",
    ]
    assert select_diagnostics(DIAGNOSTICS, {"feature:wake"}) == ["b", "c"]
    both = {"feature:shocks", "physics:compressible", "feature:turbulence"}
    assert select_diagnostics(DIAGNOSTICS, both) == ["a", "b", "c"]
    assert select_diagnostics(DIAGNOSTICS, {"feature:shocks"}) == []
