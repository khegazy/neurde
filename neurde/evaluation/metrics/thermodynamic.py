# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The metric kernels of the second law.

The kernels are the H-theorem on the collision, the entropy of the mirror state and the
regularizer of the entropy gap. ``ThermodynamicTerms`` is a separate term family because
each term scores the populations and the stability scale together and reads the lattice.
So each term takes the whole prediction (``whole_state`` in its registration). Every kernel
takes ``pred``, ``target``, ``batch``, ``model`` and ``params``, so that ``Metrics``
calls all of them the same way.

The mirror entropy and the regularizer read ``F``, ``Feq`` and the stability scale. A
solver prediction and a stabilizer task both serve them. The H-theorem reads the
collided populations, which only a solver prediction holds.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.nn.functional import relu

from neurde.config.components.metric_terms import (
    EmptyParams,
    SecondLawEqualityParams,
    ThermoScalingParams,
    ThermoSecondLawParams,
    register_metric_term,
)
from neurde.evaluation.metrics.base import (
    MetricFieldDict,
    MetricTensorOrDict,
    TermKernels,
)
from neurde.kinetic.entropy import boltzmann_h
from neurde.simulation.access import lattice_of
from neurde.utils.tensor import dtype_eps

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel
    from neurde.lattice import Lattice


class ThermodynamicTerms(TermKernels):
    """The kernels of the second law."""

    def _apply_supervised_diff_scaling(
        self, diff: torch.Tensor, params: ThermoScalingParams
    ) -> torch.Tensor:
        """Reduce ``diff`` as ``params`` says: loss type, log space, reduction."""
        if params.loss_type == "l1":
            loss = torch.abs(diff)
        else:
            loss = torch.square(diff)
        if params.log_space:
            loss = torch.log(1 + loss)
        if params.reduction == "sum":
            return torch.sum(loss)
        return torch.mean(loss)

    def _prepare_lattice_weights(
        self,
        pred: MetricFieldDict,
        model: DistributedNeurdeModel | None,
        reference_tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, Lattice, torch.Tensor]:
        """Return ``(temperature, lattice, weights)`` for metric H evaluations."""
        if model is None:
            raise ValueError("an H-function metric needs its model")
        lattice = lattice_of(model)

        T = pred.get("temperature", lattice.reference_temperature)

        # Handle scalar T for isothermal flows
        # Use reference_tensor (e.g., F) to determine correct spatial shapes
        if not isinstance(T, torch.Tensor) or T.ndim == 0:
            T_val = T if isinstance(T, (int, float)) else T.item()
            T_shape = [reference_tensor.shape[0], 1] + list(reference_tensor.shape[2:])
            T = torch.full(
                T_shape,
                T_val,
                device=self.device,
                dtype=reference_tensor.dtype,
            )

        lattice_weights = lattice.weights(T)

        # Handle time dimension alignment (Batch, Q, Time, H, W)
        # If lattice_weights is (B, Q, H, W) but ref is (B, Q, T, H, W)
        if reference_tensor.ndim == 5 and lattice_weights.ndim == 4:
            lattice_weights = lattice_weights.unsqueeze(2)
            if T.ndim == 4:
                T = T.unsqueeze(2)

        return T, lattice, lattice_weights

    @staticmethod
    def _entropy_balance_inputs(
        term: str,
        pred: MetricFieldDict,
        batch: MetricFieldDict | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, MetricFieldDict]:
        """
        Return ``(F, Feq, stability_scale, source)`` of the entropy balance of a term.

        A solver prediction holds ``F`` and ``Feq``. A stabilizer prediction echoes the
        populations its batch loaded, so it holds ``Feq`` only where the batch does.
        The populations come from ``pred`` when it holds both, else from ``batch``.
        ``source`` is the mapping that they came from, which holds the temperature.

        Args:
            term: The name of the term, for the error message.
            pred: The whole prediction. It must hold ``stability_scale``.
            batch: The flat inputs of the sample, or ``None``.

        Returns:
            The populations, their equilibrium, the scale and the mapping of the
            populations.

        Raises:
            KeyError: If no mapping holds ``stability_scale``, or no mapping holds both
                ``F`` and ``Feq``. The message names the keys of ``pred`` and ``batch``.
        """
        pred_keys = sorted(pred) if isinstance(pred, dict) else []
        batch_keys = sorted(batch) if batch is not None else None
        if "stability_scale" not in pred_keys:
            raise KeyError(
                f"{term} scores the stability scale, and the prediction has no "
                f"'stability_scale' (its keys: {pred_keys})"
            )
        for source in (pred, batch):
            if source is not None and "F" in source and "Feq" in source:
                return source["F"], source["Feq"], pred["stability_scale"], source
        raise KeyError(
            f"{term} needs the populations 'F' and their equilibrium 'Feq', and neither "
            f"the prediction (keys {pred_keys}) nor the batch (keys {batch_keys}) holds "
            "both: a stabilizer task loads 'Feq' when its dataset's `input_dists` names "
            "it"
        )

    def _mirror_entropy_diff(
        self,
        pred: MetricFieldDict,
        batch: MetricFieldDict | None,
        model: DistributedNeurdeModel | None,
    ) -> torch.Tensor:
        """Return ``H(F_mirror) - H(F_pre)`` from ``pred``, or from ``batch``."""
        F, Feq, scale, source = self._entropy_balance_inputs(
            "second_law_equality", pred, batch
        )
        F_neq = F - Feq
        temperature, lattice, _ = self._prepare_lattice_weights(source, model, F)
        h_mirror = boltzmann_h(F - scale * F_neq, lattice, temperature)
        h_pre = boltzmann_h(F, lattice, temperature)
        return h_mirror - h_pre

    @register_metric_term(
        "second_law_equality",
        params=SecondLawEqualityParams,
        whole_state=True,
        reads_equilibrium=True,
    )
    def second_law_equality(
        self,
        pred: MetricFieldDict,
        target: MetricTensorOrDict | None = None,
        batch: MetricFieldDict | None = None,
        model: DistributedNeurdeModel | None = None,
        *,
        params: SecondLawEqualityParams,
    ) -> torch.Tensor:
        """
        Enforce equal entropy of the mirror state and the populations.

        The populations are the ``F`` before the collision. The mirror state is
        ``F_mirror = F - stability_scale * (F - Feq)``. The kernel scores the difference
        of the Boltzmann H of the mirror state and of ``F``. The loss type,
        ``log_space`` and the reduction of ``params`` scale the difference. The term is
        self-supervised and needs no target. The prediction of a stabilizer holds
        ``Feq`` only when the dataset loads it, which a stabilizer task does when the
        loss holds this term. The helper that reads the lattice raises ``ValueError``
        if ``model`` is ``None``. The helper that reads the populations raises
        ``KeyError`` if neither ``pred`` nor ``batch`` holds ``F`` and ``Feq``. The
        message names the keys of both.

        Args:
            pred: The whole prediction. It holds ``stability_scale``, and ``F`` and
                ``Feq`` unless ``batch`` holds them.
            target: Unused. The term is self-supervised.
            batch: The flat inputs of the sample. It holds ``F`` and ``Feq`` when
                ``pred`` does not.
            model: The model, read for its lattice.
            params: ``loss_type`` (``mse`` or ``l1``), ``log_space`` and
                ``reduction`` (``mean`` or ``sum``).

        Returns:
            The scaled entropy difference, a scalar tensor.
        """
        del target
        diff = self._mirror_entropy_diff(pred, batch, model)
        return self._apply_supervised_diff_scaling(diff, params)

    @register_metric_term(
        "thermo_second_law", params=ThermoSecondLawParams, whole_state=True
    )
    def thermo_second_law(
        self,
        pred: MetricTensorOrDict,
        target: MetricTensorOrDict | None = None,
        batch: MetricFieldDict | None = None,
        model: DistributedNeurdeModel | None = None,
        *,
        params: ThermoSecondLawParams,
    ) -> torch.Tensor:
        """
        Penalize an increase of H over the collision.

        The H-theorem states ``H(F_collided) <= H(F_pre)``. The term is self-supervised
        and needs no target. It penalizes only the cells where ``H`` rises. The loss
        type, ``log_space`` and the reduction of ``params`` scale the rise. The loss
        sums over the space and divides by the number of cells that rise.

        The prediction must be a solver prediction with ``F_collided``. A stabilizer
        prediction has none, so the kernel does not serve a stabilizer task. The forecast
        of a solver holds the collision of every step it records, whatever the collision
        is (BGK, entropic, MRT, a learned network), with the sources and the lattice
        corrections that the step added. The populations before the collision of step
        ``t`` are those of step ``t - 1``, and those of the batch before the first step.
        The kernel scores each collision at the temperature of the state before it. It
        scores the collisions whose state before is in the forecast, which are those of
        consecutive recorded steps. A forecast of spaced steps (the log-spaced targets of
        a long validation) holds no state before most of its collisions, and the kernel
        leaves those out. A rollout with no such collision scores 0.

        Args:
            pred: The whole prediction of a solver. It holds ``F_collided``, ``F``,
                ``temperature`` and ``time_index`` for each step of the forecast.
            target: Unused. The term is self-supervised.
            batch: The flat inputs of the sample. It holds ``F``, ``temperature`` and
                ``time_index`` and is required.
            model: The model, read for its lattice. Required.
            params: ``loss_type`` (``mse`` or ``l1``), ``log_space`` and
                ``reduction`` (``mean`` or ``sum``).

        Returns:
            The reduced penalty, a scalar tensor.

        Raises:
            ValueError: If ``model`` or ``batch`` is ``None``.
            KeyError: If ``pred`` has no ``F_collided``, as with the prediction of a
                stabilizer. The message names the keys of ``pred``.
        """
        del target
        loss_type = params.loss_type
        log_space = params.log_space
        reduction = params.reduction

        if not isinstance(pred, dict) or "F_collided" not in pred:
            keys = sorted(pred) if isinstance(pred, dict) else type(pred).__name__
            raise KeyError(
                "thermo_second_law scores the collision of a solver, so the prediction "
                f"needs 'F_collided' (a stabilizer prediction has none): it has {keys}"
            )
        if model is None:
            raise ValueError("thermo_second_law on a solver needs its model")
        if batch is None:
            raise ValueError("thermo_second_law on a solver needs the batch")
        scored: torch.Tensor | None = None
        if self.is_temporal:
            lattice = lattice_of(model)
            F_collided = pred["F_collided"]
            F, T = (
                torch.cat([first.unsqueeze(2), pred[name][:, :, :-1]], dim=2)
                for first, name in (
                    (batch["F"], "F"),
                    (batch["temperature"], "temperature"),
                )
            )
            # The state before a collision is in the forecast only when the step before
            # it is: a forecast that records spaced steps holds the collision of step t
            # beside the state of an earlier step, and the pair would measure the flow.
            time = pred["time_index"].reshape(F.shape[0], -1)
            start = batch["time_index"].reshape(F.shape[0], -1)[:, -1:]
            scored = torch.flatten(
                (time - torch.cat([start, time[:, :-1]], dim=1)) == 1
            ).unsqueeze(1)
            F, F_collided, T = (
                torch.flatten(torch.movedim(x, 2, 1), start_dim=0, end_dim=1)
                for x in (F, F_collided, T)
            )
        else:
            F_collided = pred["F_collided"]
            lattice = lattice_of(model)
            F = batch["F"]
            T = pred.get("temperature")
            if T is None:
                T = torch.full_like(F[:, :1], lattice.reference_temperature)

        h_pre = boltzmann_h(F, lattice, T)
        h_collided = boltzmann_h(F_collided, lattice, T)
        # H-theorem: the Boltzmann H-function, H = sum(f*log(f/w)), must not increase
        # during the collision. This is the second law, as the thermodynamic entropy is
        # S = -k_B * H. The term enforces H(f_collided) <= H(f_current) by penalizing
        # any increase.

        # Compute diff (only positive values - violations)
        diff = relu(h_collided - h_pre)

        # Apply loss type to diff
        if loss_type == "mse":
            loss = torch.square(diff)
        else:  # l1 (default for thermo)
            loss = diff  # Already non-negative from relu

        # Apply log space if requested
        if log_space:
            loss = torch.log(1 + loss)

        # Reduce over spatial dimensions first (as in original)
        norm = torch.sum(diff > 0, dim=self.spatial_indices).clamp_min(1)
        loss = torch.sum(loss, dim=self.spatial_indices) / norm

        # Final reduction, over the collisions that the forecast holds the state before
        if scored is not None:
            loss = loss * scored
        if reduction == "sum":
            return torch.sum(loss)
        if scored is None:  # mean (default)
            return torch.mean(loss)
        return torch.sum(loss) / scored.sum().clamp_min(1)

    @register_metric_term(
        "penalize_stability_scale", whole_state=True, reads_equilibrium=True
    )
    def penalize_stability_scale(
        self,
        pred: MetricFieldDict,
        target: MetricTensorOrDict,
        batch: MetricFieldDict | None = None,
        model: DistributedNeurdeModel | None = None,
        *,
        params: EmptyParams,
    ) -> torch.Tensor:
        """
        Return the regularizer that holds the stability scale to the entropy gap.

        The value is the mean of ``(2 - stability_scale)^2 / (|H(F) - H(Feq)| + eps)``.
        Here ``H`` is the Boltzmann H of the populations and of their equilibrium. The
        helper that reads the populations raises ``KeyError`` if neither ``pred`` nor
        ``batch`` holds ``F`` and ``Feq``. The message names the keys of both.

        Args:
            pred: The whole prediction. It holds ``stability_scale``, and ``F`` and
                ``Feq`` unless ``batch`` holds them.
            target: Unused. The term is self-supervised.
            batch: The flat inputs of the sample. It holds ``F`` and ``Feq`` when
                ``pred`` does not.
            model: The model, read for its lattice. Required.
            params: The empty parameters of the term. Unused.

        Returns:
            The mean of the regularizer, a scalar tensor.
        """
        del params, target
        F, Feq, stability_scale, source = self._entropy_balance_inputs(
            "penalize_stability_scale", pred, batch
        )

        temperature, lattice, _ = self._prepare_lattice_weights(source, model, F)

        # Compute H functions in a single pass to leverage potential vectorization
        hf = boltzmann_h(F, lattice, temperature)
        hfeq = boltzmann_h(Feq, lattice, temperature)

        stability_scale_diff_sq = (2 - stability_scale).square()
        h_diff = torch.abs(hf - hfeq)
        reg_stability_scale = stability_scale_diff_sq / (h_diff + dtype_eps(h_diff))
        return reg_stability_scale.mean()
