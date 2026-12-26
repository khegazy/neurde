# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The shared network blocks DenseNet and ConvNet, and their helpers.

The file also holds the activation lookup, the layer-width resolvers and the bound that
keeps an output inside an interval. The equilibrium
closures, the entropic collisions and the FLOP formulas all build the same networks from
config. This file gives them one copy.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch
from pydantic import BaseModel as PydanticBaseModel
from torch import Tensor, nn


def resolve_layer_widths(layers: Sequence[int], input_dim: int) -> list[int]:
    """
    Replace the ``-1`` placeholders of layer widths with a concrete input dimension.

    Args:
        layers: The layer widths. A ``-1`` stands for the input dimension.
        input_dim: The width that replaces each ``-1``. It is at least 1.

    Returns:
        A new list of widths.

    Raises:
        ValueError: If *input_dim* is below 1.
    """
    if input_dim < 1:
        raise ValueError(f"input_dim must be >= 1, got {input_dim}")
    return [input_dim if width == -1 else width for width in layers]


def interval_width(delta: Tensor, lower: float, init: float, upper: float) -> Tensor:
    """
    Return the distance from *init* to the end of an interval, on the side of *delta*.

    Args:
        delta: The departure from *init*, any shape.
        lower: The lower end of the interval.
        init: A point strictly inside the interval.
        upper: The upper end of the interval.

    Returns:
        ``init - lower`` where *delta* is negative and ``upper - init`` elsewhere, with
        the shape of *delta*.
    """
    return torch.where(delta < 0.0, init - lower, upper - init)


def bound_to_interval(delta: Tensor, lower: float, init: float, upper: float) -> Tensor:
    """
    Keep ``init + delta`` inside an interval with a smooth bound.

    The value is ``init + w tanh(delta / w)``, with ``w`` the distance from *init* to the
    end of the interval that *delta* points to (:func:`interval_width`). It is
    ``init + delta`` for a *delta* well inside the interval, and saturates at the ends.

    Args:
        delta: The departure from *init*, any shape.
        lower: The lower end of the interval.
        init: The value at ``delta = 0``, strictly inside the interval.
        upper: The upper end of the interval.

    Returns:
        The bounded value, with the shape of *delta*.
    """
    width = interval_width(delta, lower, init, upper)
    return init + width * torch.tanh(delta / width)


def get_activation(activation: str) -> nn.Module:
    """
    Return the activation module that a name selects.

    Args:
        activation: ``tanh``, ``relu``, ``gelu`` or ``selu``, in any case.

    Returns:
        A new activation module.

    Raises:
        ValueError: If the name is not one of these.
    """
    name = activation.lower()
    if name == "tanh":
        return nn.Tanh()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "selu":
        return nn.SELU()
    raise ValueError(f"{activation} type {type(activation)} is not supported")


class DenseNet(nn.Module):
    """
    A stack of linear layers with an activation between them.

    The features sit on axis 1. The forward pass moves that axis last, applies the
    layers and moves it back. ``relu`` and ``gelu`` use He initialization with zero
    bias.

    Args:
        layers: The layer widths, with the input width first and the output width last.
            A ``-1`` takes the value of ``input_dim``.
        activation: The activation name between layers. The last linear layer has none.
        dtype: The dtype of the parameters.
        device: The device of the parameters.
        output_activation: The activation name after the last layer. ``None`` for none.
        input_dim: The width that replaces ``-1`` in *layers*. Required when *layers*
            has a ``-1``.

    Raises:
        ValueError: If *layers* has a ``-1`` and *input_dim* is ``None``.
    """

    def __init__(
        self,
        layers: Sequence[int],
        activation: str,
        *,
        dtype: torch.dtype,
        device: torch.device,
        output_activation: str | None = None,
        input_dim: int | None = None,
    ) -> None:
        super().__init__()

        resolved = list(layers)
        if -1 in resolved:
            if input_dim is None:
                raise ValueError(
                    "DenseNet received layer width -1 without input_dim. "
                    "Pass the concatenated feature channel count at build time."
                )
            resolved = resolve_layer_widths(resolved, input_dim)

        self.n_layers = len(resolved) - 1
        assert self.n_layers >= 1
        self.activation = get_activation(activation)

        use_he_init = activation.lower() in {"relu", "gelu"}

        self.layers = torch.nn.ModuleList()
        for i in range(self.n_layers):
            in_features = resolved[i]
            out_features = resolved[i + 1]
            linear = nn.Linear(in_features, out_features, device=device, dtype=dtype)
            if use_he_init:
                nn.init.kaiming_normal_(linear.weight, nonlinearity="relu")
                nn.init.zeros_(linear.bias)
            self.layers.append(linear)
            if i != self.n_layers - 1:
                self.layers.append(self.activation)

        if output_activation is not None:
            self.layers.append(get_activation(output_activation))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the layers to the features on axis 1.

        Args:
            x: The input, shape ``(B, C, ...)``, with ``C`` the first layer width.

        Returns:
            The output in the same layout, with the last layer width on axis 1.
        """
        x = torch.movedim(x, 1, -1)
        for lyr in self.layers:
            x = lyr(x)
        x = torch.movedim(x, -1, 1)
        return x


class ConvNet(nn.Module):
    """
    A stack of convolution layers with an activation between them.

    Args:
        layers: The channel counts, with the input count first and the output count
            last. A ``-1`` takes the value of ``input_dim``.
        kernels: One kernel size for every layer, or one kernel size for each layer.
        activation: The activation name between layers. The last convolution has none.
        N_dims: The number of spatial dimensions, 1, 2 or 3.
        dtype: The dtype of the parameters.
        device: The device of the parameters.
        padding: The ``padding`` argument of the convolution. Default ``same``.
        output_activation: The activation name after the last layer. ``None`` for none.
        input_dim: The channel count that replaces ``-1`` in *layers*. Required when
            *layers* has a ``-1``.

    Raises:
        ValueError: If *N_dims* is not 1, 2 or 3, or if *layers* has a ``-1`` and
            *input_dim* is ``None``.
    """

    def __init__(
        self,
        layers: Sequence[int],
        kernels: int | Sequence[int],
        activation: str,
        N_dims: int,
        *,
        dtype: torch.dtype,
        device: torch.device,
        padding: str = "same",
        output_activation: str | None = None,
        input_dim: int | None = None,
    ) -> None:
        super().__init__()

        if N_dims == 1:
            conv_class = nn.Conv1d
        elif N_dims == 2:
            conv_class = nn.Conv2d
        elif N_dims == 3:
            conv_class = nn.Conv3d
        else:
            raise ValueError(f"Got number of spatial dimensions {N_dims}")

        resolved = list(layers)
        if -1 in resolved:
            if input_dim is None:
                raise ValueError(
                    "ConvNet received layer width -1 without input_dim. "
                    "Pass the concatenated feature channel count at build time."
                )
            resolved = resolve_layer_widths(resolved, input_dim)

        self.n_layers = len(resolved) - 1
        assert self.n_layers >= 1
        self.activation = get_activation(activation)
        if isinstance(kernels, Iterable) and not isinstance(kernels, (str, bytes)):
            kernel_list = list(kernels)
        else:
            kernel_list = [int(kernels)] * self.n_layers

        self.layers = torch.nn.ModuleList()
        for i in range(self.n_layers):
            in_channels = resolved[i]
            out_channels = resolved[i + 1]
            conv = conv_class(
                in_channels,
                out_channels,
                kernel_list[i],
                padding=padding,
                device=device,
                dtype=dtype,
            )
            self.layers.append(conv)
            if i != self.n_layers - 1:
                self.layers.append(self.activation)

        if output_activation is not None:
            self.layers.append(get_activation(output_activation))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the convolution layers.

        Args:
            x: The input, shape ``(B, C, *spatial)``, with ``C`` the first channel
                count.

        Returns:
            The output, shape ``(B, C_out, *spatial)`` with the padding ``same``.
        """
        for lyr in self.layers:
            x = lyr(x)
        return x


def normalize_patch_size(
    patch_size: int | Sequence[int], n_dims: int
) -> tuple[int, ...]:
    """
    Expand a patch size to one entry for each spatial dimension.

    Args:
        patch_size: One size for every dimension, or one size for each dimension.
        n_dims: The number of spatial dimensions.

    Returns:
        The tuple of patch sizes.

    Raises:
        ValueError: If *patch_size* is a sequence whose length is not *n_dims*.
    """
    if isinstance(patch_size, int):
        return (patch_size,) * n_dims
    ps = tuple(patch_size)
    if len(ps) != n_dims:
        raise ValueError(
            f"vit_lambda patch_size must be int or length-{n_dims}, got {patch_size!r}."
        )
    return ps


def resolve_method_config_layer_widths[M: PydanticBaseModel](
    method_config: M, *, input_feature_channels: int, spatial_dim: int
) -> M:
    """
    Return a copy of a closure method config with its ``-1`` placeholders resolved.

    Coefficient, head and conv stacks use ``input_feature_channels``. Basis stacks use
    ``spatial_dim``, the run's ``context.grid.D``.

    Args:
        method_config: The method config, a pydantic model.
        input_feature_channels: The width that replaces ``-1`` in ``coeff_layers``,
            ``head_layers``, ``layer_widths`` and ``coeff_conv_layers``.
        spatial_dim: The width that replaces ``-1`` in ``basis_layers``.

    Returns:
        A validated copy of the same type as *method_config*.
    """
    resolved = method_config.model_dump()
    feature_keys = ("coeff_layers", "head_layers", "layer_widths", "coeff_conv_layers")
    basis_keys = ("basis_layers",)

    for key in feature_keys:
        layers = resolved.get(key)
        if isinstance(layers, list) and -1 in layers:
            resolved[key] = resolve_layer_widths(layers, input_feature_channels)

    for key in basis_keys:
        layers = resolved.get(key)
        if isinstance(layers, list) and -1 in layers:
            resolved[key] = resolve_layer_widths(layers, spatial_dim)

    return type(method_config).model_validate(resolved)
