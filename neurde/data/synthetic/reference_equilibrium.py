# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Resolve the numeric reference closure that generates the targets of synthetic data.

The module resolves that closure from a ``learned_equilibrium`` config, builds it, and
evaluates it on a batch. It also checks the dataset ``input_observables`` against the
learned closure config.

It is separate from ``dataset.py`` because it holds config rules with no sampling of
states. ``dataset.py`` and ``equilibrium_targets.py`` call it, and
``docs/tutorials/random-pretraining.qmd`` cites it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch

from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.closure_base import ClosureConfig
from neurde.config.components.learned_closure import LearnedClosure
from neurde.equilibrium_closures import get_equilibrium
from neurde.equilibrium_closures.registry import (
    EQUILIBRIUM_REGISTRY,
    list_equilibrium_types,
)
from neurde.fields import Fields
from neurde.normalization import SOLVER_UNITS
from neurde.solver.base.learned import LearnedComponent

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.equilibrium_closures.base_equilibrium import BaseEquilibrium
    from neurde.logging import NeurdeProcessLog

_LEARNED_EQUILIBRIUM = "learned_equilibrium"


def learned_closure_input_observable_labels(
    learned_closure_config: LearnedClosure,
) -> list[str]:
    """
    Return the ``input_observables`` of a learned closure config as plain strings.

    Args:
        learned_closure_config: The learned equilibrium config.

    Returns:
        The labels, in the order of the config. An empty list when the config sets none.

    Raises:
        ValueError: If ``input_observables`` is a string, or one of its entries is not a
            plain string.
    """
    observables = learned_closure_config.input_observables or []
    if isinstance(observables, str):
        raise ValueError(
            "synthetic_equilibrium only supports plain-string learned_closure "
            f"input_observables; got {observables!r}."
        )
    labels: list[str] = []
    for item in observables:
        if isinstance(item, str):
            labels.append(item)
            continue
        raise ValueError(
            "synthetic_equilibrium only supports plain-string learned_closure "
            f"input_observables; got {item!r}."
        )
    return labels


def validate_dataset_input_observables(
    dataset_input_observables: list[str] | str | None,
    learned_closure_config: LearnedClosure,
) -> None:
    """
    Check that the dataset ``input_observables`` match the learned closure config.

    The value ``all`` is a shorthand for all the observables that the learned closure model
    consumes. The dataset resolves it at sample time.

    Args:
        dataset_input_observables: The ``input_observables`` of the dataset.
        learned_closure_config: The learned equilibrium config.

    Raises:
        ValueError: If the dataset sets none, or the list differs from that of the
            config.
    """
    # ``'all'`` is accepted as a shorthand meaning "all observables that the
    # learned_closure model consumes"; it is resolved at sample time.
    if (
        isinstance(dataset_input_observables, str)
        and dataset_input_observables == "all"
    ):
        return
    if dataset_input_observables is None:
        raise ValueError(
            "synthetic_equilibrium requires dataset input_observables matching "
            "the learned_closure config (or 'all')."
        )
    expected = learned_closure_input_observable_labels(learned_closure_config)
    if list(dataset_input_observables) != expected:
        raise ValueError(
            "dataset input_observables must exactly match learned_closure input_observables "
            f"(got {dataset_input_observables!r}, expected {expected!r})."
        )


def _validate_numeric_reference_type(eq_type: str) -> None:
    from neurde.equilibrium_closures import load_plugins

    load_plugins()
    cls = EQUILIBRIUM_REGISTRY.get(eq_type)
    if cls is None or issubclass(cls, LearnedComponent):
        _, numeric_types = list_equilibrium_types()
        raise ValueError(
            f"reference_equilibrium {eq_type!r} is not a numeric closure. "
            f"Available numeric types: {numeric_types}."
        )


def resolve_reference_equilibrium_config(
    closure_config: ClosureConfig,
) -> ClosureConfig:
    """
    Resolve the numeric equilibrium config that generates the synthetic targets.

    A ``learned_equilibrium`` config must name a ``reference_equilibrium``. The result
    is the block of that numeric closure, with the input and output lists that the
    learned config states. A fixed numeric closure cannot be pretrained.

    Args:
        closure_config: The closure config of the learned closure model.

    Returns:
        The config of the numeric reference closure.

    Raises:
        ValueError: If the config is not a ``learned_equilibrium`` config, or it names
            no ``reference_equilibrium``. Also if the named closure is not a numeric
            one.
    """
    if isinstance(closure_config, LearnedClosure):
        reference = closure_config.reference_equilibrium
        if reference is None:
            raise ValueError(
                "learned_equilibrium configs used for synthetic_equilibrium "
                "require reference_equilibrium naming the numeric closure."
            )
        _validate_numeric_reference_type(reference.type)
        lists = {
            "input_dists": closure_config.input_dists,
            "input_observables": closure_config.input_observables,
            "output_dists": closure_config.output_dists,
        }
        return reference.model_copy(
            update={key: value for key, value in lists.items() if value is not None}
        )

    from neurde.equilibrium_closures import load_plugins

    load_plugins()
    eq_type = closure_config.type
    cls = EQUILIBRIUM_REGISTRY.get(eq_type)
    if cls is not None and not issubclass(cls, LearnedComponent):
        raise ValueError(
            f"closure type {eq_type!r} is a fixed numeric closure; "
            "synthetic pretrain applies only to learned_equilibrium with "
            "reference_equilibrium."
        )
    raise ValueError(
        f"Unsupported closure type {eq_type!r} for synthetic_equilibrium pretrain."
    )


def build_reference_equilibrium(
    closure_config: ClosureConfig,
    population: str,
    *,
    lattice_config: LatticeConfig,
    context: NeurdeContext,
    logger: NeurdeProcessLog,
) -> BaseEquilibrium[Any]:
    """
    Build the numeric reference equilibrium that generates the targets.

    Args:
        closure_config: The closure config of the learned closure model.
        population: Label of the population.
        lattice_config: The lattice block.
        context: The context of the physics that the equilibrium belongs to. The
            equilibrium computes on its device.
        logger: The logger of the dataset.

    Returns:
        The reference equilibrium.
    """
    reference_config = resolve_reference_equilibrium_config(closure_config)
    return get_equilibrium(
        reference_config,
        population,
        lattice_config,
        context=context,
        logger=logger,
    )


def _sample_fields(
    equilibrium_model: BaseEquilibrium[Any],
    observables: Mapping[str, torch.Tensor],
    states: Mapping[str, torch.Tensor] | None,
) -> Fields:
    """Return the carrier of a batch of states, in the dtype and device of the model."""
    device = equilibrium_model.numeric.device
    dtype = equilibrium_model.numeric.dtype
    observables_on_device = {
        key: value.to(device=device, dtype=dtype) for key, value in observables.items()
    }
    states_on_device = {
        key: value.to(device=device, dtype=dtype)
        for key, value in (states or {}).items()
    }
    # Synthetic samples are drawn in the frame the model computes in; stating it is
    # what lets the model take them unconverted.
    return Fields.ephemeral(
        dists={},
        mesoscopic=states_on_device,
        observables=observables_on_device,
        units=SOLVER_UNITS,
        normalization_type="none",
    )


def compute_equilibrium_batch(
    equilibrium_model: BaseEquilibrium[Any],
    population_label: str,
    observables: Mapping[str, torch.Tensor],
    states: Mapping[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """
    Compute the equilibrium populations of a batch of states.

    Args:
        equilibrium_model: The reference equilibrium.
        population_label: Label of the population.
        observables: The macroscopic fields, shape ``(B, C, *spatial)``, in solver
            units.
        states: Per-sample equilibrium parameters, such as ``Cv``. None sets none.

    Returns:
        The populations ``<label>eq``: ``(B, Q, *spatial)`` for a scalar population, or
        the vector form for a vector population.

    Raises:
        KeyError: If the equilibrium model does not produce ``<label>eq``.
    """
    fields = _sample_fields(equilibrium_model, observables, states)
    equilibrium_model(fields)
    target_key = f"{population_label}eq"
    if target_key not in fields.dists:
        raise KeyError(
            f"Equilibrium model did not produce {target_key!r}; "
            f"available keys: {sorted(fields.dists)}."
        )
    return fields.dists[target_key]


def edge_ratio_batch(
    equilibrium_model: BaseEquilibrium[Any],
    observables: Mapping[str, torch.Tensor],
    states: Mapping[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """
    Compute how close a batch of states is to the edge of the closure's support.

    Args:
        equilibrium_model: The reference equilibrium.
        observables: The macroscopic fields, shape ``(B, C, *spatial)``, in solver
            units.
        states: Per-sample equilibrium parameters, such as ``Cv``. None sets none.

    Returns:
        The ratio of each cell, shape ``(B, 1, *spatial)``. A state with a ratio below 1
        has an equilibrium on the lattice. A closure that does not state the edge of its
        states makes the function raise ``NotImplementedError``.
    """
    return equilibrium_model.edge_ratio(
        _sample_fields(equilibrium_model, observables, states)
    )
