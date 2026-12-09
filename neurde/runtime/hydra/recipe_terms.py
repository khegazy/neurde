# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What a run takes from its recipe: the terms whose conditions the run meets.

A recipe (``configs/task/<task>/``) lists every term it knows. A term is a loss term of
a training task or a diagnostic of an evaluation. Each term has the facts it applies
under. So one recipe serves every physics and every flow. The loss term that scores a
shock is on when the case says it has shocks. The one that scores a magnetic field is on
when the physics is MHD. A fact is a ``kind:value`` string:

* ``physics:<type>``: the case's physics.
* ``feature:<tag>``: a tag of the case's ``features:``.
* ``stabilizer:<type>``: the type of the model's stabilizer.
* ``targets:<name>``: a mesoscopic variable the dataset supervises.

``when`` lists facts that must all hold. ``any`` lists facts of which at least one must
hold. ``unless`` lists facts that must not hold. ``metric`` names the function when the
key of the term is not the name. ``target_dists`` in an ``observables`` list stands for
the target populations of the dataset.

``task_recipe.py`` imports this file. It is separate because it chooses terms from plain
mappings and facts and reads no config object, so a test exercises the rule alone.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

CONDITIONS = ("when", "any", "unless")


def applies(term: Mapping[str, Any], facts: Collection[str]) -> bool:
    """
    Tell whether a term applies under a set of facts.

    Args:
        term: The recipe term, with the optional keys ``when``, ``any`` and ``unless``.
        facts: The ``kind:value`` facts of the run.

    Returns:
        True if every ``when`` fact holds, at least one ``any`` fact holds, and no
        ``unless`` fact holds. A term with none of the keys applies.
    """
    return (
        set(term.get("when", ())) <= set(facts)
        and (not term.get("any") or bool(set(term["any"]) & set(facts)))
        and not set(term.get("unless", ())) & set(facts)
    )


def select_loss_terms(
    terms: Mapping[str, Mapping[str, Any]],
    facts: Collection[str],
    target_dists: list[str],
) -> dict[str, dict[str, Any]]:
    """
    Select the terms of the recipe that apply under the facts, keyed by their metric.

    A term with no condition that is keyed by a metric patches the conditioned term that
    applies as that metric. It stands alone when no conditioned term does. That is what
    ``task.train.loss.mse.scale=2`` on the command line writes.

    Args:
        terms: The loss terms of the recipe, by key.
        facts: The ``kind:value`` facts of the run.
        target_dists: The target populations of the dataset. They replace
            ``target_dists`` in an ``observables`` list.

    Returns:
        The body of each selected term without its condition keys, by metric.

    Raises:
        ValueError: If two conditioned terms both apply as one metric.
    """
    chosen: dict[str, dict[str, Any]] = {}
    patches: dict[str, dict[str, Any]] = {}
    for key, term in terms.items():
        if not applies(term, facts):
            continue
        metric = term.get("metric", key)
        body = {k: v for k, v in term.items() if k not in (*CONDITIONS, "metric")}
        if any(condition in term for condition in CONDITIONS):
            if metric in chosen:
                raise ValueError(
                    f"loss terms {key!r} and another both apply as {metric!r} under "
                    f"the facts {sorted(facts)}: a metric is one term, so tighten "
                    "their conditions"
                )
            chosen[metric] = body
        else:
            patches[metric] = {**patches.get(metric, {}), **body}
    selected = {
        metric: {**chosen.get(metric, {}), **patches.get(metric, {})}
        for metric in (*chosen, *(m for m in patches if m not in chosen))
    }
    for body in selected.values():
        observables = body.get("observables")
        if isinstance(observables, list) and "target_dists" in observables:
            body["observables"] = [
                name
                for entry in observables
                for name in (target_dists if entry == "target_dists" else [entry])
            ]
    return selected


def select_diagnostics(
    terms: Mapping[str, Mapping[str, Any]], facts: Collection[str]
) -> list[str]:
    """
    Select the diagnostic functions of the recipe terms that apply under the facts.

    Each term names the functions it adds in ``functions``. A function that two terms
    share is listed once, at its first place.

    Args:
        terms: The diagnostic terms of the recipe, by key.
        facts: The ``kind:value`` facts of the run.

    Returns:
        The function names, in order and without repeats.
    """
    chosen: dict[str, None] = {}
    for term in terms.values():
        if applies(term, facts):
            chosen.update(dict.fromkeys(term["functions"]))
    return list(chosen)
