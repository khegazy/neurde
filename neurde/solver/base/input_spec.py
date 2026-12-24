# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define ``InputSpec``, the input labels and featurizing calculators of a component.

The file also holds the functions that build the spec from a model config and that lay
out its features. It sits in ``solver.base``, not in one family. Numeric and learned
components of every family import it: the equilibrium closures, the LBM collisions, the
effective-viscosity network and the task recipe.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from pydantic import BaseModel as PydanticBaseModel

from neurde.calculators import Calculator
from neurde.config.collisions.common.base_collision import CollisionConfigBase
from neurde.config.components.calculators import DistRef
from neurde.config.components.closure_base import ClosureConfig
from neurde.fields import Fields
from neurde.fields.constants import TIME_KEYS
from neurde.fields.variables.spec import observable_label_channels
from neurde.physics_schemes.registry import mass_observable_names

if TYPE_CHECKING:
    from neurde.calculators import CalculatorContext, ChannelDims


def shape_reference_tensor(
    observables: Mapping[str, torch.Tensor],
    *,
    input_observables: Sequence[str],
    input_dists: Sequence[str],
    dists: Mapping[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """
    Pick the tensor that sets the batch and spatial layout of scalar channels.

    The function prefers a configured input observable, then an input dist, then a mass
    observable. It then takes any other spatial observable. A spatial observable has
    three dimensions or more.

    Args:
        observables: The macroscopic fields, by label.
        input_observables: The configured input observable labels.
        input_dists: The configured input dist labels.
        dists: The dists by label, or ``None`` when the caller has none.

    Returns:
        The first tensor found in that order.

    Raises:
        KeyError: If no spatial observable or dist tensor exists.
    """
    for label in input_observables:
        tensor = observables.get(label)
        if tensor is not None and tensor.ndim >= 3:
            return tensor
    if dists is not None:
        for label in input_dists:
            tensor = dists.get(label)
            if tensor is not None:
                return tensor
    for label in mass_observable_names():
        tensor = observables.get(label)
        if tensor is not None and tensor.ndim >= 3:
            return tensor
    for key, tensor in observables.items():
        if key in TIME_KEYS:
            continue
        if isinstance(tensor, torch.Tensor) and tensor.ndim >= 3:
            return tensor
    raise KeyError(
        "Cannot infer broadcast layout: no spatial observable or dist tensor "
        f"among input_observables={list(input_observables)!r}, "
        f"input_dists={list(input_dists)!r}."
    )


@dataclass(frozen=True)
class InputSpec:
    """
    The input labels of a component and the calculators that featurize them.

    The labels are dists and observables.

    Every component that names its inputs has one. A numeric component has one too,
    because the entropic collision reads ``F`` and ``Feq``. A learned component
    also builds the features of its network from it.

    Args:
        input_dists: The dist labels, in the order of the config. A calculator's outputs
            stand where the calculator stands. The order is the channel order of the
            features.
        input_observables: The observable labels, in the same order rule.
        input_observables_all: Whether the config states ``all``. Then the features take
            every observable of the fields except the time keys.
        input_dist_calculator: The calculator that computes the dist inputs. ``None``
            when the config names no dists.
        input_variable_calculator: The calculator that computes the observable inputs.
            ``None`` when the config names no observables.
    """

    input_dists: tuple[str, ...]
    input_observables: tuple[str, ...]
    input_observables_all: bool
    input_dist_calculator: Calculator | None
    input_variable_calculator: Calculator | None

    @property
    def pointwise(self) -> bool:
        """
        Whether the features of a cell are a function of the fields of that cell alone.

        A calculator that differentiates reads the neighbours of the cell.
        """
        return all(
            calculator.pointwise
            for calculator in (
                self.input_dist_calculator,
                self.input_variable_calculator,
            )
            if calculator is not None
        )

    def feature_channels(self, dims: ChannelDims) -> int:
        """
        Count the channels of the concatenated features.

        The count is after calculator expansion. It follows
        ``torch.concatenate(..., dim=1)`` of the resolved labels.

        Args:
            dims: The spatial dimension and the population count of the run.

        Returns:
            The number of channels.

        Raises:
            ValueError: If ``input_observables_all`` is true, because the labels are
                then unresolved.
        """
        if self.input_observables_all:
            raise ValueError(
                "input_feature_channels requires input_observables: 'all' to be "
                "resolved before model construction"
            )
        return sum(
            self._label_channels(label, dims, self.input_dist_calculator)
            for label in self.input_dists
        ) + sum(
            self._label_channels(label, dims, self.input_variable_calculator)
            for label in self.input_observables
        )

    @staticmethod
    def _label_channels(
        label: str, dims: ChannelDims, calculator: Calculator | None
    ) -> int:
        """Channel count for one resolved feature label in the concatenated input."""
        channels = calculator.channels(label, dims) if calculator is not None else None
        if channels is not None:
            return channels
        if label.endswith("eq") or label in {"F", "G", "H", "Heq"}:
            return dims.Q
        return observable_label_channels(label, spatial_dim=dims.D)

    def build_features(
        self,
        fields: Fields,
        *,
        solver: CalculatorContext,
        parameters: Mapping[str, Any] | None,
        component: str,
    ) -> torch.Tensor:
        """
        Concatenate the featurized dist and observable channels of a carrier.

        The method reads the partition views of *fields* and fills the missing
        calculator inputs through
        :meth:`~neurde.calculators.composite.Calculator.compute_missing`. It then
        resolves the configured labels, including the physics scalars of *parameters*.
        An observable that is in no partition and is no scalar parameter raises
        ``KeyError``. A parameter that is a nested mapping raises ``TypeError``. A
        tensor parameter with more than one element raises ``ValueError``.

        Args:
            fields: The carrier to read.
            solver: The context that the calculators compute in.
            parameters: The physics parameters. A scalar one stands in for an observable
                that the fields lack. ``None`` means no parameters.
            component: The name of the component, for error messages.

        Returns:
            The features, shape ``(B, C, *spatial)``, with the dists first and then the
            observables. ``C`` is :meth:`feature_channels`.
        """
        feature_dists: Mapping[str, torch.Tensor] = fields.dists
        if self.input_dist_calculator is not None:
            feature_dists = {
                **fields.dists,
                **self.input_dist_calculator.compute_missing(
                    fields, solver, partition="dists"
                ),
            }

        feature_observables: Mapping[str, torch.Tensor] = fields.observables
        if self.input_variable_calculator is not None:
            feature_observables = {
                **fields.observables,
                **self.input_variable_calculator.compute_missing(
                    fields, solver, partition="observables"
                ),
            }

        dist_tensors = [feature_dists[label] for label in self.input_dists]
        if self.input_observables_all:
            observable_tensors = [
                feature_observables[key]
                for key in sorted(feature_observables)
                if key not in TIME_KEYS
            ]
        else:
            shape_reference = shape_reference_tensor(
                feature_observables,
                input_observables=self.input_observables,
                input_dists=self.input_dists,
                dists=feature_dists,
            )
            observable_tensors = [
                self._observable(
                    label,
                    feature_observables,
                    parameters,
                    shape_reference=shape_reference,
                    component=component,
                )
                for label in self.input_observables
            ]
        return torch.concatenate(dist_tensors + observable_tensors, dim=1)

    @staticmethod
    def _observable(
        label: str,
        observables: Mapping[str, torch.Tensor],
        parameters: Mapping[str, Any] | None,
        *,
        shape_reference: torch.Tensor,
        component: str,
    ) -> torch.Tensor:
        """
        Return one input channel of a label.

        The channel is a macroscopic field of the batch. Otherwise it is a scalar key of
        ``physics.parameters``, broadcast to ``(B, 1, *spatial)`` on *shape_reference*.
        That case is typical for a fixed-regime HDF5 finetuning whose rollout lacks the
        field.

        Args:
            label: The observable label.
            observables: The macroscopic fields, by label.
            parameters: The physics parameters, or ``None``.
            shape_reference: The tensor that gives the batch, spatial layout, dtype and
                device.
            component: The name of the component, for error messages.

        Returns:
            The field, or the broadcast parameter.

        Raises:
            KeyError: If the label is in neither the observables nor the parameters.
            TypeError: If the parameter is a nested mapping.
            ValueError: If the parameter is a tensor with more than one element.
        """
        if label in observables:
            return observables[label]

        value = (parameters or {}).get(label)
        if value is None:
            raise KeyError(
                f"Missing {component} input observable {label!r}; it is neither "
                "present in observables, computed by a calculator, nor defined as a "
                "fixed physics system parameter."
            )
        if isinstance(value, Mapping):
            raise TypeError(
                f"System parameter {label!r} is a nested mapping and cannot be "
                f"used as a {component} input feature; list a scalar key instead "
                "(e.g. 'dynamic_viscosity', 'reynolds', 'specific_heat_ratio')."
            )
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                raise ValueError(
                    f"System parameter {label!r} must be scalar when used as "
                    f"a fallback observable, got shape {tuple(value.shape)}."
                )
            value = value.item()
        shape = (shape_reference.shape[0], 1, *shape_reference.shape[2:])
        return torch.full(
            shape,
            float(value),
            dtype=shape_reference.dtype,
            device=shape_reference.device,
        )


def with_resolved_observables[ConfigT: PydanticBaseModel](
    model_config: ConfigT, core_observables: Sequence[str]
) -> ConfigT:
    """
    Return a copy of a config with ``input_observables: "all"`` replaced.

    The copy lists *core_observables* instead of ``all``. A config that does not state
    ``all``, or has no such field, comes back as it is.

    Args:
        model_config: The model config.
        core_observables: The run's core observables
            (``NeurdeContext.core_observables``).

    Returns:
        The copy, or *model_config* itself when nothing is replaced.
    """
    if getattr(model_config, "input_observables", None) == "all":
        return model_config.model_copy(
            update={"input_observables": list(core_observables)}
        )
    return model_config


def resolve_input_spec(model_config: PydanticBaseModel) -> InputSpec:
    """
    Expand the input labels of a config into an input spec.

    The labels are ``input_dists`` and ``input_observables``. The function always
    resolves the labels from the config. A numeric collision or equilibrium can
    declare ``input_dists`` too. The labels keep the order of the config, with a
    calculator's outputs where the calculator stands. That order is the channel order of
    the features, and so of the first layer of a trained network.

    Args:
        model_config: The model config. It can lack either field.

    Returns:
        The input spec.
    """
    # Not every model config has both fields (a piecewise collision has no observables).
    input_dists_raw: Sequence[DistRef] = (
        getattr(model_config, "input_dists", None) or []
    )
    input_observables_raw: Sequence[DistRef] | str = (
        getattr(model_config, "input_observables", None) or []
    )

    input_dist_calculator = (
        Calculator(input_dists_raw, featurize=True) if input_dists_raw else None
    )
    input_dists = (
        list(dict.fromkeys(input_dist_calculator.feature_labels))
        if input_dist_calculator is not None
        else []
    )

    input_observables_all = (
        isinstance(input_observables_raw, str) and input_observables_raw == "all"
    )
    if input_observables_all or isinstance(input_observables_raw, str):
        input_variable_calculator = None
        input_observables: list[str] = []
    elif input_observables_raw:
        input_variable_calculator = Calculator(input_observables_raw, featurize=True)
        input_observables = list(
            dict.fromkeys(input_variable_calculator.feature_labels)
        )
    else:
        input_variable_calculator = None
        input_observables = []

    return InputSpec(
        input_dists=tuple(input_dists),
        input_observables=tuple(input_observables),
        input_observables_all=input_observables_all,
        input_dist_calculator=input_dist_calculator,
        input_variable_calculator=input_variable_calculator,
    )


def require_recorded_derivatives(
    component: ClosureConfig | CollisionConfigBase,
    recorded: Collection[str] | None,
    *,
    weights_name: str,
    case_id: str,
) -> None:
    """
    Refuse a component that runs on its own and reads a field the rollout lacks.

    A closure or a collision that trains or evaluates on its own has no grid. It
    cannot take the derivative that a vorticity or a divergence needs, so the rollout
    must record it.

    Args:
        component: The config of the component.
        recorded: The observables that every sample carries. None for generated samples,
            which have nothing to refuse.
        weights_name: What ``weights`` calls the component, for the message.
        case_id: The case of the rollout, for the message.

    Raises:
        ValueError: If the component reads a derived field that the rollout did not
            record.
    """
    if recorded is None:
        return
    calculator = resolve_input_spec(component).input_variable_calculator
    if calculator is None:
        return
    if missing := calculator.labels_needing_grid(recorded):
        method = getattr(component, "method", None)
        label = component.type if method is None else f"{component.type}, {method}"
        raise ValueError(
            f"the {weights_name} model ({label}) reads {missing}, which "
            f"the rollout of {case_id!r} did not record. A model that runs on its "
            "own has no grid to derive it from. Add the field to "
            "`physics.output_variables` of the case and simulate again."
        )
