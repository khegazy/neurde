# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the metric terms of a loss and an eval: the envelope and the ``params``.

The envelope (supervision, scale, monitor_only, cadence) is shared across terms. The
registry holds each metric name with its kernel and the model that validates its
``params``. ``register_metric_term`` fills it. A package adds a term with it, and a
config that names the term validates its ``params`` with the model that the package
registers. This file is separate from training.py and evaluation.py because both embed
the terms and :mod:`neurde.evaluation.metrics` reads them.

The file sits in the config layer, below the kernels. The kernels of Neurde register
when ``neurde.evaluation.metrics.plugins`` loads, so a lookup loads it by name.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from pydantic import BaseModel, ConfigDict, Field

from neurde.config.plugins import ensure_package_plugins


class SupervisionSpec(BaseModel):
    """
    The variables of a metric and its per-channel weights.

    The trainer and the Metrics loop read it.
    """

    model_config = ConfigDict(extra="forbid")

    # The names of the observable fields the term scores. The string `all` scores every
    # observable that prediction and target share, one at a time. A whole-state term
    # takes the list `[all]`. `None` names none.
    observables: list[str] | str | None = None
    # The names of the mesoscopic fields the term scores, such as `stability_scale`.
    # `None` names none.
    mesoscopic: list[str] | None = None
    # One weight for each scored variable, observables first and then mesoscopic. It
    # multiplies the term's value for that variable. `None` weights every variable 1.
    # `observables: all` ignores it.
    variable_scales: list[float] | None = None


class LossEnvelope(SupervisionSpec):
    """
    A loss term's weight and when it is scored.

    Training scores the term every ``every_n_steps`` optimizer steps, counting from step
    0. Validation scores it only when ``on_validation`` is true. ``enabled: false``
    turns the term off in both. A term that is expensive to evaluate, such as the
    Jacobian penalty of a DEQ, is spaced out with the cadence. The cadence does not
    rescale its weight.
    """

    # The weight of the term in the total loss. It multiplies the value of every
    # variable of the term.
    scale: float = 1.0
    # When true, the run computes and reports the term but does not add it to the loss.
    monitor_only: bool = False
    # When false, neither training nor validation scores the term.
    enabled: bool = True
    # Training scores the term on the global steps that are a multiple of this count,
    # from step 0. The cadence does not rescale `scale`.
    every_n_steps: int = Field(default=1, ge=1)
    # Whether validation scores the term.
    on_validation: bool = True


class EvalEnvelope(SupervisionSpec):
    """The envelope of an evaluation metric, with no loss scale and no monitor_only."""

    pass


class MetricParams(BaseModel):
    """
    The base of the ``params`` of a metric.

    A package extends it for its own term.
    """

    model_config = ConfigDict(extra="forbid")


class EmptyParams(MetricParams):
    """The ``params`` of a metric that takes none."""


class HuberParams(MetricParams):
    """The ``params`` of the Huber loss."""

    # The error size at which `torch.nn.HuberLoss` changes from a quadratic to a linear
    # penalty.
    delta: float = 1e-4


class ShellBandParams(MetricParams):
    """The ``params`` of a shell-energy band metric."""

    # The first Fourier shell of the band. Shell `n` holds the modes with `round(|m|) =
    # n`, with `m` the integer mode index. `include_zero` replaces it with 0.
    min_shell: int = 1
    # The last Fourier shell of the band. `None` takes every shell above `min_shell`.
    max_shell: int | None = None
    # Whether the band starts at shell 0, the mean, in place of `min_shell`.
    include_zero: bool = False


class WeightedMseParams(MetricParams):
    """The ``params`` of the weighted MSE metric."""

    # The weight of the target residual `|stability_scale - 2|` in the factor `1 +
    # w_non_bgk |residual|` of each error. `0` gives the plain MSE.
    w_non_bgk: float = 100.0
    normalize_by_target_rms: bool = True
    """
    Divide the error of each sample by the RMS of its target residual.

    The error is then O(1) without an output scale. When false, the loss is the plain
    weighted MSE of the residual.
    """


class ThermoScalingParams(MetricParams):
    """The shared knobs of the H-theorem and mirror-entropy metrics."""

    # The penalty on the error: `mse` squares it and `l1` takes its absolute value.
    loss_type: Literal["mse", "l1"]
    # Whether to replace the penalty `x` by `log(1 + x)`.
    log_space: bool = False
    # Whether the penalty is averaged (`mean`) or summed (`sum`) over its entries.
    reduction: Literal["mean", "sum"] = "mean"


class ThermoSecondLawParams(ThermoScalingParams):
    """The ``params`` of the ``thermo_second_law`` metric."""

    # The penalty on the rise of H, as above. `l1` is the default of this metric.
    loss_type: Literal["mse", "l1"] = "l1"


class SecondLawEqualityParams(ThermoScalingParams):
    """The ``params`` of the ``second_law_equality`` metric."""

    # The penalty on the entropy difference, as above. `mse` is the default of this
    # metric.
    loss_type: Literal["mse", "l1"] = "mse"


@dataclass(frozen=True, slots=True)
class MetricTermRegistration:
    """
    What a metric name stands for: its kernel and the facts that read its config.

    ``register_metric_term`` makes one for each name.
    """

    # The function that scores one variable. It takes the ``Metrics`` object first,
    # then ``pred``, ``target``, ``batch`` and ``model`` and the keyword ``params``.
    kernel: Callable[..., torch.Tensor]
    # The model that validates the ``params`` of the term.
    params: type[MetricParams]
    # The ``params`` that the authored ones override. A shell-band term holds the first
    # shell of its band here.
    default_params: Mapping[str, Any] = field(default_factory=dict)
    # Whether the term scores the whole prediction, so that its observables are the
    # list ``[all]`` and not the string ``all``.
    whole_state: bool = False
    # Whether the term reads the scratch bags that a forward left beside its prediction.
    # The bags are not tensors, so the call hands them to the term with the prediction.
    reads_scratch: bool = False
    # Whether the term needs the spatial shape of the grid. A mask then does not
    # flatten the cells for it.
    requires_spatial_shape: bool = False
    # Whether the term reads ``Feq`` beside ``F`` and the stability scale. A stability
    # task loads ``Feq`` for the run when its loss holds such a term. The prediction of
    # a stabilizer echoes the populations of its batch.
    reads_equilibrium: bool = False


METRIC_TERM_REGISTRY: dict[str, MetricTermRegistration] = {}
"""The metric terms by the name that a ``loss`` or an ``evaluation`` block uses."""


def register_metric_term[K: Callable[..., torch.Tensor]](
    name: str,
    *,
    params: type[MetricParams] = EmptyParams,
    defaults: Mapping[str, Any] | None = None,
    whole_state: bool = False,
    reads_scratch: bool = False,
    requires_spatial_shape: bool = False,
    reads_equilibrium: bool = False,
) -> Callable[[K], K]:
    """
    Return a decorator that registers a metric kernel and its ``params`` under a name.

    The kernel is a function (or a method of a term family) that takes the ``Metrics``
    object first. Then it takes ``pred``, ``target``, ``batch`` and ``model``, and the
    keyword ``params``, an instance of the model that ``params`` names here. It returns
    the score of one variable as a tensor. A kernel can register under several names,
    each with its own defaults.

    The decorator accepts a second registration of the same kernel with the same
    facts. It raises ``ValueError`` when the name belongs to another registration. It
    returns the kernel unchanged.

    Args:
        name: The key of a ``loss`` or ``evaluation`` block that selects the term.
        params: The model that validates the ``params`` of the term.
        defaults: The ``params`` that the authored ones override. ``None`` gives none.
        whole_state: True if the term scores the whole prediction.
        reads_scratch: True if the term reads the scratch bags of the forward.
        requires_spatial_shape: True if the term needs the spatial shape of the grid.
        reads_equilibrium: True if the term reads ``Feq`` beside ``F``.

    Returns:
        The decorator.
    """

    def decorator(kernel: K) -> K:
        registration = MetricTermRegistration(
            kernel=kernel,
            params=params,
            default_params=dict(defaults or {}),
            whole_state=whole_state,
            reads_scratch=reads_scratch,
            requires_spatial_shape=requires_spatial_shape,
            reads_equilibrium=reads_equilibrium,
        )
        existing = METRIC_TERM_REGISTRY.get(name)
        if existing is not None and existing != registration:
            raise ValueError(
                f"Metric term {name!r} is already registered to {existing.kernel!r}; "
                f"cannot register {kernel!r}."
            )
        METRIC_TERM_REGISTRY[name] = registration
        return kernel

    return decorator


def metric_term_registration(name: str) -> MetricTermRegistration:
    """
    Return the registration of a metric name.

    A name that is not registered is looked for among the built-in terms and the
    plugins before it is refused.

    Args:
        name: The metric name as the YAML states it.

    Returns:
        The kernel, the ``params`` model and the facts of the term.

    Raises:
        ValueError: If no term is registered under the name. The message lists the
            registered names.
    """
    if name not in METRIC_TERM_REGISTRY:
        ensure_package_plugins("neurde.evaluation.metrics")
    registration = METRIC_TERM_REGISTRY.get(name)
    if registration is None:
        raise ValueError(
            f"Unknown metric term {name!r}; the registered ones are "
            f"{sorted(METRIC_TERM_REGISTRY)}. A new one registers its kernel with "
            "register_metric_term (see neurde/config/components/metric_terms.py)"
        )
    return registration


EMPTY_PARAMS = EmptyParams()


class _EvalTermBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # As in `SupervisionSpec`.
    observables: list[str] | str | None = None
    # As in `SupervisionSpec`.
    mesoscopic: list[str] | None = None
    # As in `SupervisionSpec`.
    variable_scales: list[float] | None = None
    # The authored `params` of the metric. `parse_params_for_metric` validates them.
    # Empty means the defaults of the metric.
    params: dict[str, Any] = Field(default_factory=dict)


def parse_params_for_metric(name: str, raw: Mapping[str, Any]) -> MetricParams:
    """
    Validate the ``params`` of a composed metric name.

    The defaults are specific to the name. A shell-band metric takes its default
    ``min_shell`` under the authored values. A name that no one registered raises
    ``ValueError``.

    Args:
        name: The metric name as the YAML states it.
        raw: The authored ``params`` mapping.

    Returns:
        The validated params model of the metric.
    """
    registration = metric_term_registration(name)
    return registration.params.model_validate({**registration.default_params, **raw})


@dataclass(frozen=True, slots=True)
class LossTerm:
    """A loss term: its envelope and the params of its metric."""

    # The variables, weight and cadence of the term, shared by every metric.
    envelope: LossEnvelope
    # The params of the metric, as the model that its registration names.
    params: MetricParams

    def authored(self) -> dict[str, Any]:
        """
        Return the term as a recipe writes it.

        Returns:
            A flat mapping with ``params`` nested, which :func:`parse_loss_term` reads
            back.
        """
        return _authored(self.envelope, self.params)


@dataclass(frozen=True, slots=True)
class EvalTerm:
    """An evaluation term: its envelope and the params of its metric."""

    # The variables of the term, with no loss scale and no cadence.
    envelope: EvalEnvelope
    # The params of the metric, as the model that its registration names.
    params: MetricParams

    def authored(self) -> dict[str, Any]:
        """
        Return the term as a recipe writes it.

        Returns:
            A flat mapping with ``params`` nested, which :func:`parse_eval_term` reads
            back.
        """
        return _authored(self.envelope, self.params)


def _authored(envelope: SupervisionSpec, params: BaseModel) -> dict[str, Any]:
    body = envelope.model_dump(exclude_none=True)
    if params_body := params.model_dump(exclude_none=True):
        body["params"] = params_body
    return body


def dump_terms(
    terms: Mapping[str, MetricTerm] | None,
) -> dict[str, dict[str, Any]] | None:
    """
    Dump a term map in the recipe form that the parse functions read.

    ``parse_loss_map`` and ``parse_eval_map`` read the form, so a config that is saved
    loads again.

    Args:
        terms: The terms by metric name, or None.

    Returns:
        The recipe form of each term by metric name, or None when ``terms`` is None.
    """
    if terms is None:
        return None
    return {name: term.authored() for name, term in terms.items()}


MetricTerm = LossTerm | EvalTerm


def parse_loss_term(name: str, raw: Mapping[str, Any]) -> LossTerm:
    """
    Parse the authored mapping of one loss term.

    Args:
        name: The metric name as the YAML states it.
        raw: The authored term: the envelope keys and a nested ``params`` mapping.

    Returns:
        The loss term.
    """
    envelope = LossEnvelope.model_validate(
        {key: value for key, value in raw.items() if key != "params"}
    )
    params = parse_params_for_metric(name, raw.get("params", {}))
    return LossTerm(envelope=envelope, params=params)


def parse_eval_term(name: str, raw: Mapping[str, Any]) -> EvalTerm:
    """
    Parse the authored mapping of one evaluation term.

    Args:
        name: The metric name as the YAML states it.
        raw: The authored term: the supervision keys and a nested ``params`` mapping.

    Returns:
        The evaluation term.
    """
    body = _EvalTermBody.model_validate(dict(raw))
    envelope = EvalEnvelope(
        observables=body.observables,
        mesoscopic=body.mesoscopic,
        variable_scales=body.variable_scales,
    )
    params = parse_params_for_metric(name, body.params)
    return EvalTerm(envelope=envelope, params=params)


def parse_loss_map(raw: object) -> dict[str, LossTerm] | None:
    """
    Parse the authored ``loss`` mapping of metric name to term.

    Args:
        raw: The authored mapping, whose values are mappings or loss terms, or None.

    Returns:
        The loss terms by metric name, or None when ``raw`` is None.

    Raises:
        TypeError: If ``raw`` or one of its values is not a mapping or a loss term.
    """
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise TypeError("loss must be a mapping of metric name to term config")
    out: dict[str, LossTerm] = {}
    for name, term_raw in raw.items():
        if isinstance(term_raw, LossTerm):
            out[str(name)] = term_raw
        elif isinstance(term_raw, Mapping):
            out[str(name)] = parse_loss_term(str(name), term_raw)
        else:
            raise TypeError(
                f"loss[{name!r}] must be a mapping; got {type(term_raw).__name__}"
            )
    return out


def parse_eval_map(raw: object) -> dict[str, EvalTerm] | None:
    """
    Parse the authored ``evaluation`` mapping of metric name to term.

    Args:
        raw: The authored mapping, whose values are mappings or evaluation terms, or
            None.

    Returns:
        The evaluation terms by metric name, or None when ``raw`` is None.

    Raises:
        TypeError: If ``raw`` or one of its values is not a mapping or an evaluation
            term.
    """
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise TypeError("evaluation must be a mapping of metric name to term config")
    out: dict[str, EvalTerm] = {}
    for name, term_raw in raw.items():
        if isinstance(term_raw, EvalTerm):
            out[str(name)] = term_raw
        elif isinstance(term_raw, Mapping):
            out[str(name)] = parse_eval_term(str(name), term_raw)
        else:
            raise TypeError(
                f"evaluation[{name!r}] must be a mapping; got {type(term_raw).__name__}"
            )
    return out
