# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold the parts of the entropy-root DEQ models that do not depend on the solver.

The parts are the convolution stacks, the warm start of the latent state from a scale,
and the entropy problem. The geometry of the entropy problem (``H``, ``H'`` and the
Newton step) hints the network.

Both :class:`~neurde.solver.lbm.collisions.entropic.learned.entropy_root_deq.EntropyRootDEQ`
(torchdeq) and :class:`~neurde.solver.lbm.collisions.entropic.learned.native_deq.NativeDEQ`
(the native solver) are built from these parts. The parts stay apart from both models,
because each model imports them.

References:
  - [@Ansumali2002]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import torch
import torch.nn as nn
from torch import Tensor

from neurde.constants import ELBM_BGK_ALPHA
from neurde.context.numeric import Numeric
from neurde.fields import Fields
from neurde.kinetic.entropy import entropy_h
from neurde.lattice import Lattice
from neurde.solver.lbm.collisions.entropic.numeric.entropy_root import (
    calculate_entropy_alpha,
    project_alpha_positive_populations,
)
from neurde.utils.ml.layers import interval_width
from neurde.utils.newton.direction import scalar_newton_direction
from neurde.utils.tensor import dtype_eps

if TYPE_CHECKING:
    from neurde.solver.lbm.collisions.common.learned_collision import (
        LearnedCollision,
    )


def get_conv_cls(n_dims: int) -> type[nn.Conv1d | nn.Conv2d | nn.Conv3d]:
    """
    Return the convolution class for *n_dims* spatial dimensions.

    Args:
        n_dims: The number of spatial dimensions. A value outside 1 to 3 gives
            ``nn.Conv2d``.

    Returns:
        The class ``nn.Conv1d``, ``nn.Conv2d`` or ``nn.Conv3d``.
    """
    return {1: nn.Conv1d, 2: nn.Conv2d, 3: nn.Conv3d}.get(n_dims, nn.Conv2d)


def odd_kernel(name: str, value: int) -> int:
    """
    Check that a convolution kernel size is a positive odd integer.

    A kernel of size ``k`` keeps the size of the grid with padding ``k // 2``.

    Args:
        name: The name of the option, for the error message.
        value: The kernel size.

    Returns:
        The kernel size, unchanged.

    Raises:
        ValueError: If *value* is below 1 or even.
    """
    if value < 1 or value % 2 == 0:
        raise ValueError(f"{name} must be a positive odd int, got {value!r}")
    return value


ACTIVATIONS: dict[str, type[nn.Module]] = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
}
"""The activation classes, by the name that a config uses."""


def symlog(x: Tensor, gain: float = 1.0) -> Tensor:
    """
    Compress *x* with ``sign(x) log(1 + gain |x|)``.

    Args:
        x: The values to compress, any shape.
        gain: The multiplier of ``|x|`` inside the logarithm.

    Returns:
        The compressed values, same shape as *x*.
    """
    return torch.sign(x) * torch.log1p(torch.abs(x) * gain)


class FeatureEncoder(nn.Module):
    """
    The encoder of the input features, which runs once before the DEQ loop.

    It computes ``z = φ₂(φ₁(x))`` with two convolutions of size ``kernel_size``. The
    log-compressed features balance the channel scales upstream, in the feature normalization of ``LearnedCollision``.

    Args:
        in_channels: The number of input channels.
        hidden_dim: The number of channels of the output ``z``.
        n_dims: The number of spatial dimensions.
        dtype: The precision of the weights.
        device: The device of the weights.
        activation_cls: The class of the activation after each convolution.
        kernel_size: The size of the convolution kernel. It must be odd and positive.
    """

    net: nn.Sequential

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int,
        n_dims: int = 2,
        *,
        dtype: torch.dtype,
        device: torch.device,
        activation_cls: type[nn.Module] = nn.ReLU,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        conv_cls = get_conv_cls(n_dims)
        k = odd_kernel("encoder_kernel", kernel_size)
        pad = k // 2

        def activation() -> nn.Module:
            return (
                activation_cls(inplace=True)
                if activation_cls is nn.ReLU
                else activation_cls()
            )

        self.net = nn.Sequential(
            conv_cls(
                in_channels, hidden_dim, k, padding=pad, device=device, dtype=dtype
            ),
            activation(),
            conv_cls(
                hidden_dim, hidden_dim, k, padding=pad, device=device, dtype=dtype
            ),
            activation(),
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Encode the features *x*.

        Args:
            x: The input features, shape ``(B, in_channels, *grid)``.

        Returns:
            The latent context ``z``, shape ``(B, hidden_dim, *grid)``.
        """
        return self.net(x)


UPDATE_HINT_CHANNELS = 4
"""
The number of input channels of the map beyond the injection.

They are the bounded state and three physics hints.
"""


def update_net(
    hidden_dim: int,
    n_dims: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
    activation_cls: type[nn.Module],
    num_layers: int,
    kernel_size: int,
) -> nn.Sequential:
    """
    Build the convolution stack of the DEQ map f_θ(z, tanh(y), hints).

    The readout is a pointwise convolution. The layers above it do the spatial mixing.
    The readout starts near zero. So the map starts near BGK, and every layer receives
    gradients from the first update.

    Args:
        hidden_dim: The number of channels of the injection and of the hidden layers.
        n_dims: The number of spatial dimensions.
        dtype: The precision of the weights.
        device: The device of the weights.
        activation_cls: The class of the activation after each layer.
        num_layers: The number of layers, readout included. Fewer than 3 gives 3.
        kernel_size: The size of the convolution kernel. It must be odd and positive.

    Returns:
        The stack. It maps ``hidden_dim + UPDATE_HINT_CHANNELS`` channels to one channel.
    """
    conv_cls = get_conv_cls(n_dims)
    k = odd_kernel("update_kernel", kernel_size)
    pad = k // 2

    def conv(in_channels: int, out_channels: int) -> nn.Module:
        return conv_cls(
            in_channels, out_channels, k, padding=pad, device=device, dtype=dtype
        )

    layers: list[nn.Module] = [
        conv(hidden_dim + UPDATE_HINT_CHANNELS, hidden_dim),
        activation_cls(),
    ]
    for _ in range(max(0, num_layers - 3)):
        layers.extend([conv(hidden_dim, hidden_dim), activation_cls()])
    readout = conv_cls(hidden_dim // 2, 1, 1, device=device, dtype=dtype)
    layers.extend([conv(hidden_dim, hidden_dim // 2), activation_cls(), readout])
    net = nn.Sequential(*layers)
    nn.init.normal_(readout.weight, 0.0, 0.01)
    if readout.bias is not None:
        nn.init.zeros_(readout.bias)
    return net


def init_conservatively(model: nn.Module, *, keep: nn.Module) -> None:
    """
    Set the weights of the convolutions of *model* near zero, except those of *keep*.

    Args:
        model: The model whose convolutions the function initializes.
        keep: The module to leave as it is. It is the readout, which is initialized
            apart.
    """
    for m in model.modules():
        if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d)) and m is not keep:
            nn.init.normal_(m.weight, 0, 0.01)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


@dataclass(frozen=True)
class HintGains:
    """
    How the physics hints are scaled before they enter the network.

    Args:
        physics_hint: The direction hint. ``newton`` gives the Newton step and
            ``derivative`` gives the derivative ``dH/dα``.
        residual: The gain of the residual hint.
        newton: The gain of the Newton hint.
        derivative: The gain of the derivative hint.
    """

    physics_hint: Literal["newton", "derivative"]
    residual: float
    newton: float
    derivative: float


@dataclass(frozen=True)
class EntropyProblem:
    """
    The entropy balance ``H(f + α(f_eq − f)) − H(f_pre) = 0`` of one batch.

    The problem holds the populations, their equilibrium, the lattice weights and the
    pre-collision ``H``, in the precision of the run.

    Args:
        F: The populations, shape ``(B, Q, *grid)``.
        F_eq: The equilibrium of the populations, same shape as *F*.
        weights: The lattice weights at the temperature of the cells.
        H_pre: The pre-collision ``H``.
        numeric: The run's precision and guards.
    """

    F: Tensor
    F_eq: Tensor
    weights: Tensor
    H_pre: Tensor
    numeric: Numeric

    @classmethod
    def from_fields(
        cls,
        fields: Fields,
        *,
        dist_label: str,
        lattice: Lattice,
        numeric: Numeric,
    ) -> EntropyProblem:
        """
        Build the problem from the populations in *fields*.

        Args:
            fields: The run's fields. The temperature comes from the observables when
                present, and from the reference temperature of the lattice otherwise.
            dist_label: The label of the population. Its equilibrium is under the label
                with ``eq`` appended.
            lattice: The velocity set.
            numeric: The run's precision and guards.

        Returns:
            The problem, in the precision of *numeric*.
        """
        F = numeric.tensor(fields.dists[dist_label])
        F_eq = numeric.tensor(fields.dists[dist_label + "eq"])
        temperature = fields.observables.get(
            "temperature", numeric.tensor(lattice.reference_temperature)
        )
        if temperature.ndim < 2:
            temperature = temperature.view(*([1, 1] + [1] * (F.ndim - 2)))
        temperature = numeric.tensor(temperature)
        weights = numeric.tensor(lattice.weights(temperature))
        H_pre = torch.nan_to_num(entropy_h(F, weights), 0.0)
        return cls(F, F_eq, weights, H_pre, numeric)

    def select(self, rows: Tensor) -> EntropyProblem:
        """
        Return the problem of the samples *rows* of the batch alone.

        Args:
            rows: The indices of the samples in the batch.

        Returns:
            The problem restricted to those samples.
        """
        weights = self.weights if self.weights.shape[0] == 1 else self.weights[rows]
        return EntropyProblem(
            self.F[rows],
            self.F_eq[rows],
            weights,
            self.H_pre[rows],
            self.numeric,
        )

    def project(self, alpha: Tensor) -> Tensor:
        """
        Project *alpha* to the largest scale toward BGK with positive populations.

        Args:
            alpha: The scale, shape ``(B, 1, *grid)``.

        Returns:
            The projected scale, same shape as *alpha*.
        """
        projected, _ = project_alpha_positive_populations(
            self.F,
            self.F_eq,
            alpha,
            alpha_ref=torch.full_like(alpha, ELBM_BGK_ALPHA),
            floor=self.numeric.floor,
        )
        return projected

    @torch.no_grad()
    def hints(
        self, alpha: Tensor, lower: float, gains: HintGains
    ) -> tuple[Tensor, Tensor, Tensor]:
        """
        Compute the residual, direction and instability hints at ``alpha``.

        The hints guide the map without being differentiated through. The entropy and
        Newton evaluations stay in the precision of the run and out of the graph.

        Args:
            alpha: The scale at which to evaluate the hints.
            lower: The lower end of the interval of the scale, ``alpha_min``. It bounds
                *alpha* below.
            gains: The gains that scale the hints.

        Returns:
            A tuple of three tensors. They are the residual hint, the direction hint and
            the instability hint.
        """
        alpha = self.project(torch.clamp(alpha, min=lower))
        H_alpha, dH_dalpha = calculate_entropy_alpha(
            self.F, self.F_eq, self.weights, alpha
        )
        residual = torch.nan_to_num(H_alpha - self.H_pre, 0.0)
        dH_dalpha = torch.nan_to_num(dH_dalpha, 0.0)

        residual_hint = symlog(residual, gains.residual)
        if gains.physics_hint == "newton":
            direction, _ = scalar_newton_direction(
                residual,
                dH_dalpha,
                derivative_floor=self.numeric.eps,
                fallback_sign=-1.0,
            )
            direction_hint = torch.tanh(
                torch.clamp(-direction, -1.0, 1.0) * gains.newton
            )
        else:
            direction_hint = symlog(dH_dalpha, gains.derivative)
        instability_hint = torch.clamp(
            torch.log1p(1.0 / (torch.abs(dH_dalpha) + self.numeric.eps)), 0.0, 5.0
        )
        return residual_hint, direction_hint, instability_hint


def unbound_scale(scale: Tensor, lower: float, init: float, upper: float) -> Tensor:
    """
    Invert :func:`~neurde.utils.ml.layers.bound_to_interval`.

    Args:
        scale: The bounded scale, any shape. A scale at an end of the interval is taken a
            rounding inside it.
        lower: The lower end of the interval.
        init: The scale at a departure of zero.
        upper: The upper end of the interval.

    Returns:
        The departure whose bounded scale is *scale*, of the same shape.
    """
    delta = scale - init
    width = interval_width(delta, lower, init, upper)
    eps = dtype_eps(delta)
    return width * torch.atanh(torch.clamp(delta / width, -1.0 + eps, 1.0 - eps))


def warm_start_state(
    collision: LearnedCollision[Any], fields: Fields, shape: tuple[int, ...]
) -> Tensor:
    """
    Return the latent state whose scale is that of the last step.

    The state is detached. The field it reads is the one that the model wrote with its
    graph attached, which would chain the graph across the steps of a rollout.

    Args:
        collision: The model, whose normalization and interval map the state to a scale.
        fields: The run's fields, with the ``entropic_scale`` of the last step if any.
        shape: The shape of the state, ``(B, 1, *grid)``.

    Returns:
        The state in the run's precision. It is that of the initial scale when there is no
        last scale or it has another batch size.
    """
    previous = fields.mesoscopic.get("entropic_scale")
    if previous is None or previous.shape[0] != shape[0]:
        delta = collision.numeric.zeros(shape)
    else:
        delta = unbound_scale(
            previous.detach().to(dtype=collision.numeric.dtype),
            *collision.config.scale_bounds,
        )
    return collision.feature_normalize(delta, output=True)
