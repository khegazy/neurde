# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The loss and evaluation terms, bound to their kernels and applied to a sample.

``Metrics`` inherits the four term families, resolves each configured term to a kernel
and applies it to a supervised sample under a mask. The family modules hold kernels
only. This file is the one place that parses the metric config and runs a loss or an
evaluation. ``neurde.evaluation.metrics`` re-exports ``Metrics``.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from neurde.config.components.metric_terms import (
    HuberParams,
    LossEnvelope,
    MetricParams,
    MetricTerm,
    MetricTermRegistration,
    SupervisionSpec,
    metric_term_registration,
)
from neurde.data.sample import PhysicsBuckets, SupervisedSample
from neurde.evaluation.metrics.pointwise import PointwiseTerms
from neurde.evaluation.metrics.spectral import SpectralTerms
from neurde.evaluation.metrics.stabilizer import StabilizerTerms
from neurde.evaluation.metrics.thermodynamic import ThermodynamicTerms
from neurde.io.rollout.layout import TIME_KEYS
from neurde.simulation.access import solver_of
from neurde.utils.tensor import get_shape

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel


@dataclass
class _ResolvedMetricTerm:
    term: MetricTerm
    registration: MetricTermRegistration
    params: MetricParams
    invoke: Callable[..., torch.Tensor]
    observables: list[str]
    mesoscopic: list[str]
    obs_is_all: bool
    variable_names: list[str]
    scale: torch.Tensor
    variable_scales: torch.Tensor
    monitor_only: bool


def _parse_supervision(
    envelope: SupervisionSpec,
) -> tuple[list[str], list[str], bool]:
    """Return the observable names, the mesoscopic names and the ``all`` flag."""
    obs_raw = envelope.observables
    meso_list = list(envelope.mesoscopic or [])
    obs_is_all = isinstance(obs_raw, str) and obs_raw == "all"
    if obs_is_all:
        obs_list: list[str] = []
    elif obs_raw is None:
        obs_list = []
    elif isinstance(obs_raw, str):
        obs_list = [obs_raw]
    else:
        obs_list = list(obs_raw)
    return obs_list, meso_list, obs_is_all


class Metrics(PointwiseTerms, SpectralTerms, ThermodynamicTerms, StabilizerTerms):
    """
    The terms of a loss or an evaluation, resolved to kernels and applied to a sample.

    A call applies every active term to a supervised sample, under an optional mask. It
    returns the weighted sum and the value of each term. A term name that no one
    registered raises ``ValueError``, which lists the registered names. A term with no
    variable name, or with ``variable_scales`` of the wrong length, fails an assertion.
    A registered kernel is called with this object first, so it reads the run facts of
    :class:`~neurde.evaluation.metrics.base.TermKernels` and the helpers of the families.

    Args:
        config: The terms by registered name, each with its envelope and its params.
            ``None`` configures no term.
        N_spatial_dims: The number of spatial axes of the fields.
        is_temporal: True if the fields have a time axis.
        device: The device of the tensors that the terms make.

    Attributes:
        metric_names: The metric names ``<term>-<variable>`` of each term, keyed by term
            name.

    Raises:
        TypeError: If the params of a term are not the type that its name expects.
        ValueError: If a term name is not registered, or a whole-state term names its
            observables as the string ``all``.
    """

    def __init__(
        self,
        config: Mapping[str, MetricTerm] | None,
        N_spatial_dims: int,
        is_temporal: bool,
        device: torch.device,
    ) -> None:
        self._terms: dict[str, _ResolvedMetricTerm] = {}
        self.N_spatial_dims = N_spatial_dims
        self.is_temporal = is_temporal
        self.device = device
        self.spatial_indices = tuple(-1 - i for i in range(self.N_spatial_dims))

        self.metric_names: dict[str, list[str]] = {}
        for fxn_name, term in (config or {}).items():
            if fxn_name == "huber_loss" and isinstance(term.params, HuberParams):
                self._huber_loss_fn = torch.nn.HuberLoss(delta=term.params.delta)

            # Refuses a name that is no term, listing the ones that are.
            registration = metric_term_registration(fxn_name)
            expected = registration.params
            if not isinstance(term.params, expected):
                raise TypeError(
                    f"metric {fxn_name!r} expects params type {expected.__name__}, "
                    f"got {type(term.params).__name__}"
                )

            obs_list, meso_list, obs_is_all = _parse_supervision(term.envelope)
            if obs_is_all and registration.whole_state:
                raise ValueError(
                    f"{fxn_name} scores the whole state: write its observables as the "
                    "list [all]. The string 'all' means every observable, one at a "
                    "time, which this term cannot read."
                )
            assert obs_list or meso_list or obs_is_all, (
                f"Metric function {fxn_name} needs at least one variable name in "
                f"``observables`` or ``mesoscopic``, or ``observables: all``."
            )
            variable_names = obs_list + meso_list
            if isinstance(term.envelope, LossEnvelope):
                scale_val = term.envelope.scale
                monitor_only = term.envelope.monitor_only
            else:
                scale_val = 1.0
                monitor_only = False
            var_scales = term.envelope.variable_scales
            if var_scales is None:
                var_scales = [1.0] * len(variable_names)
            assert len(variable_names) == len(var_scales), (
                f"Metric function {fxn_name}: ``variable_scales`` length "
                f"({len(var_scales)}) must match the combined "
                f"observables+mesoscopic length ({len(variable_names)})."
            )
            self._terms[fxn_name] = _ResolvedMetricTerm(
                term=term,
                registration=registration,
                params=term.params,
                invoke=functools.partial(registration.kernel, self, params=term.params),
                observables=obs_list,
                mesoscopic=meso_list,
                obs_is_all=obs_is_all,
                variable_names=variable_names,
                scale=torch.tensor(scale_val, device=self.device),
                variable_scales=torch.tensor(var_scales, device=self.device),
                monitor_only=monitor_only,
            )
            self.metric_names[fxn_name] = [
                self.get_metric_name(fxn_name, var_name) for var_name in variable_names
            ]

    @property
    def terms(self) -> Mapping[str, MetricTerm]:
        """The configured terms, the objects of the composed train config."""
        return {name: entry.term for name, entry in self._terms.items()}

    @staticmethod
    def get_metric_name(fxn_name: str, var_name: str) -> str:
        """
        Return the name of the metric of a term on a variable.

        Args:
            fxn_name: The name of the term.
            var_name: The name of the variable.

        Returns:
            ``<fxn_name>-<var_name>``.
        """
        return f"{fxn_name}-{var_name}"

    def _align_mask_to_field(
        self, mask: torch.Tensor, field: torch.Tensor
    ) -> torch.Tensor:
        """Broadcast a bulk or fluid mask to the shape of ``field`` for indexing."""
        aligned = mask.to(device=self.device, dtype=torch.bool)
        target_ndim = field.ndim
        while aligned.ndim > target_ndim:
            squeezed = False
            for axis in range(1, aligned.ndim - 1):
                if aligned.shape[axis] == 1:
                    aligned = aligned.squeeze(axis)
                    squeezed = True
                    break
            if not squeezed:
                break
        while aligned.ndim < target_ndim:
            aligned = aligned.unsqueeze(1)
        return aligned.expand(field.shape)

    def _erode_fluid_mask_for_stencil(
        self,
        mask: torch.Tensor,
        field: torch.Tensor,
        *,
        N_spatial_dims: int,
    ) -> torch.Tensor:
        """
        Return the mask that is True only where a one-cell stencil stays in fluid.

        Full-field stencil metrics, such as the total variation, then see neither solid
        interiors nor fluid-solid interfaces.

        Args:
            mask: The boolean mask of the fluid.
            field: The field the mask is aligned to.
            N_spatial_dims: The number of spatial axes. They are the last axes of
                ``field``.

        Returns:
            The eroded boolean mask, the shape of ``field``.
        """
        aligned = self._align_mask_to_field(mask, field)
        valid = aligned
        # Spatial axes are the last N_spatial_dims of the field.
        for i in range(N_spatial_dims):
            axis = field.ndim - 1 - i
            valid = (
                valid
                & torch.roll(aligned, shifts=1, dims=axis)
                & torch.roll(aligned, shifts=-1, dims=axis)
            )
        return valid

    def _fluid_stencils(
        self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Zero ``pred`` and ``target`` where a one-cell stencil leaves the fluid.

        A stencil term, such as the total variation, then sees neither solid interiors
        nor interfaces.

        Args:
            pred: The prediction.
            target: The target, the same shape as ``pred``.
            mask: The boolean mask of the fluid.

        Returns:
            The pair ``(pred, target)`` after the zeroing.
        """
        scale = self._erode_fluid_mask_for_stencil(
            mask, pred, N_spatial_dims=self.N_spatial_dims
        ).to(dtype=pred.dtype)
        return pred * scale, target * scale

    def _masked_field_slices(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        *,
        N_spatial_dims: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Flatten ``pred`` and ``target`` to the cells of the mask."""
        field_mask = self._align_mask_to_field(mask, pred)
        B, C, T, _spatial_dims = get_shape(pred, N_spatial_dims)
        masked_pred = pred[field_mask]
        masked_target = target[field_mask]
        if T is None:
            return masked_pred.view(B, C, -1), masked_target.view(B, C, -1)
        return masked_pred.view(B, C, T, -1), masked_target.view(B, C, T, -1)

    def is_active(
        self,
        name: str,
        global_step: int | None = None,
        *,
        for_training: bool = True,
    ) -> bool:
        """
        Tell whether the term ``name`` is scored on this step.

        The envelope is a :class:`LossEnvelope`. Training takes ``every_n_steps``, and
        every step when no step is given. Validation takes ``on_validation``.
        ``enabled: false`` turns the term off in both. An evaluation term has no
        cadence.

        Args:
            name: The name of the term.
            global_step: The training step. ``None`` counts as a step that scores every
                term.
            for_training: If true, apply the training cadence. Otherwise apply the
                validation flag.

        Returns:
            True if the term is scored.
        """
        envelope = self._terms[name].term.envelope
        if not isinstance(envelope, LossEnvelope):
            return True
        if not envelope.enabled:
            return False
        if not for_training:
            return envelope.on_validation
        return global_step is None or global_step % envelope.every_n_steps == 0

    def __call__(
        self,
        supervised: SupervisedSample,
        *,
        model: DistributedNeurdeModel | None = None,
        mask: torch.Tensor | None = None,
        global_step: int | None = None,
        for_training: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Score a supervised sample with every active term.

        The function skips a term that is not active. For a solver, it asserts that the
        prediction and the target share the same time indices. A term that names
        ``observables: all`` takes every key that the prediction and the target share,
        except the time keys and ``deq_info``.

        Args:
            supervised: The sample, with its predictions set.
            model: The model, passed to the kernels. ``None`` for a kernel that does not
                read it.
            mask: The boolean mask of the fluid cells, broadcast to each field. ``None``
                scores every cell.
            global_step: The training step, for the cadence of the terms.
            for_training: If true, apply the training cadence. Otherwise apply the
                validation flag.

        Returns:
            A tuple ``(total, result)``. ``total`` is the sum of the weighted terms, and
            a term with ``monitor_only`` does not count. ``result`` maps each metric
            name to its weighted value.

        Raises:
            KeyError: If a variable has no prediction.
        """
        assert supervised.preds is not None
        preds = supervised.flat_preds()
        targets = supervised.flat_targets()
        inputs = supervised.flat_inputs()

        if "time_index" in preds and model is not None:
            from neurde.solver.base import BaseSolver

            # A rollout's prediction is indexed by the same time axis as its
            # target, and every family that produces one is a solver. One step has no time axis on the
            # prediction (``(B,)``) and one on the target (``(B, 1, 1)``), so the
            # comparison is of the flat sequences, not of two broadcast shapes.
            if isinstance(solver_of(model), BaseSolver):
                assert torch.equal(
                    preds["time_index"].reshape(-1), targets["time_index"].reshape(-1)
                )
        result = {}
        total: torch.Tensor | None = None
        for fxn_name, resolved in self._terms.items():
            if not self.is_active(fxn_name, global_step, for_training=for_training):
                continue

            # Build the variable list for this loss. If ``observables: all`` was
            # specified, expand to all keys common to preds and targets at call
            # time (we don't know them at init time).
            if resolved.obs_is_all:
                _skip = TIME_KEYS | {"deq_info"}
                meso_set = set(resolved.mesoscopic)
                expanded = [
                    k
                    for k in preds.keys()
                    if k in targets and k not in _skip and k not in meso_set
                ]
                var_names = expanded + list(resolved.mesoscopic)
                var_scales = [1.0] * len(var_names)
            else:
                var_names = resolved.variable_names
                var_scales = resolved.variable_scales

            # Loop through and calculate metrics.
            for var_name, var_scale in zip(var_names, var_scales, strict=True):
                if resolved.registration.reads_scratch:
                    _pred = {**preds, **supervised.preds.scratch}
                    _target = targets
                elif var_name == "all":
                    _pred = preds
                    _target = targets
                elif mask is not None and fxn_name == "total_variation_diminishing":
                    _pred, _target = self._fluid_stencils(
                        preds[var_name], targets[var_name], mask
                    )
                elif (
                    mask is not None
                    and not resolved.registration.requires_spatial_shape
                ):
                    _pred = preds[var_name]
                    _target = targets[var_name]
                    _pred, _target = self._masked_field_slices(
                        _pred, _target, mask, N_spatial_dims=self.N_spatial_dims
                    )
                else:
                    _pred = preds.get(var_name)

                    _target = targets[var_name]

                if _pred is None:
                    raise KeyError(
                        f"Variable {var_name} not found in predictions and no fallback available."
                    )
                metric = resolved.invoke(
                    pred=_pred,
                    target=_target,
                    model=model,
                    batch=inputs,
                )
                del _pred, _target

                delta = resolved.scale * var_scale * metric
                if not resolved.monitor_only:
                    total = delta if total is None else total + delta
                result[self.get_metric_name(fxn_name, var_name)] = delta
        if total is None:
            total = torch.zeros((), device=self.device)
        return total, result

    def total_variation_between_states(
        self,
        preds: PhysicsBuckets,
        targets: PhysicsBuckets,
        previous: dict[str, torch.Tensor],
        *,
        n_samples: int,
        mask: torch.Tensor | None,
        global_step: int | None,
        weight: float,
    ) -> torch.Tensor:
        """
        Return the total-variation term of the states that a spaced block scores.

        A spaced block scores each state with one differentiable step. A plain call sees
        the states as a batch of rollouts of one step, which cost nothing.

        ``preds`` and ``targets`` hold the states of ``n_samples`` rollouts, one step
        each. The batch axis runs over the samples and then the states
        (``merge_batch_time``). The total variation of a monotone scheme falls from any
        state to a later one, spaced or not. So the rise is taken between successive
        states. The first state is compared with ``previous``, the last state of the
        chunk before. The call replaces ``previous`` with its own last state, detached,
        so the gradient stops at a chunk boundary. The first state of a block has none
        to compare with, as the first step of a consecutive one. ``weight`` scales the
        mean over the pairs scored here. The chunks of a block then together count each
        pair once, whatever split the memory forced.

        Args:
            preds: The predicted states.
            targets: The target states.
            previous: The last state of the chunk before, for each variable. The call
                updates it.
            n_samples: The number of rollouts in the batch.
            mask: The boolean mask of the fluid cells. ``None`` scores every cell.
            global_step: The training step, for the cadence of the term.
            weight: The factor that scales the mean, so that the chunks of a block count
                each pair once.

        Returns:
            The weighted term, a scalar tensor. It is zero when the term is not
            configured or not active.

        Raises:
            ValueError: If the term names its observables as ``all``.
            NotImplementedError: If ``mask`` moves in time.
        """
        name = "total_variation_diminishing"
        if name not in self._terms or not self.is_active(name, global_step):
            return torch.zeros((), device=self.device)
        resolved = self._terms[name]
        if resolved.obs_is_all:
            raise ValueError(f"{name} names its observables, not `all`")
        if mask is not None and mask.shape[2] != 1:
            raise NotImplementedError(
                f"{name} on spaced targets is not built for a mask that moves in time"
            )
        flat_preds, flat_targets = preds.merge(), targets.merge()

        def by_sample_and_time(merged: torch.Tensor) -> torch.Tensor:
            # (B * S, C, 1, ...) with the samples outermost -> (B, C, S, ...)
            states = merged.reshape(n_samples, -1, *merged.shape[1:]).squeeze(3)
            return states.transpose(1, 2)

        total = torch.zeros((), device=self.device)
        for var_name, var_scale in zip(
            resolved.variable_names, resolved.variable_scales, strict=True
        ):
            pred = by_sample_and_time(flat_preds[var_name])
            target = by_sample_and_time(flat_targets[var_name])
            last = pred[:, :, -1:].detach()
            if var_name in previous:
                pred = torch.cat([previous[var_name], pred], dim=2)
                target = torch.cat([target[:, :, :1], target], dim=2)
            previous[var_name] = last
            if mask is not None:
                pred, target = self._fluid_stencils(pred, target, mask)
            metric = resolved.invoke(pred=pred, target=target, model=None, batch=None)
            if not resolved.monitor_only:
                total = total + weight * resolved.scale * var_scale * metric
        return total
