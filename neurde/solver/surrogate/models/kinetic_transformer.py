# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The conservative kinetic transformer and its unconstrained twin.

Both surrogates read the observables ``(rho, u)`` of one frame and return those of the frame one
step later. They share one hidden stream: blocks of a periodic ``3 x 3`` convolution,
global attention and an MLP. The twin adds a head and conserves nothing. The kinetic
transformer lifts the observables to the populations of an isothermal lattice, lets the stream set the gates of ``n_layers`` transports with a
collision after each but the last, and projects the populations back to observables. A collision
after the last transport would leave the moments, and so the output, unchanged.

The transport moves population ``i`` from a cell ``x`` to the cells of a window as a flux
``psi_i(x, d) = f_i(x) g_i(x, d)``. Every unit that leaves a cell arrives in another, so
the sum of each population over the grid is exact. The collision adds
``P_perp (w * g)`` to the populations of one cell, with ``P_perp`` the projector onto the
kernel of the moment map. The mass and the momentum of the cell are exact. The two
together conserve the mass and the momentum of the grid by construction.

The file is separate from ``block_cnn.py`` because the network is not a stack of
convolutions. It lifts the observables to populations, so it needs their physical values: the
kinetic transformer reads and writes them in the units of the carrier, and the twin
recovers them from the input map. It holds both surrogates
because they differ only in what they do with the output of the stream. The hidden stream
runs in the dtype of its parameters. The lift, the transport, the collision and the
projection run in the dtype of the carrier, so that the conserved totals are exact to the
precision of the run.
"""

from __future__ import annotations

import math
from typing import override

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812

from neurde.lattice import Lattice
from neurde.solver.surrogate.network import NetworkSurrogate
from neurde.solver.surrogate.registry import register_surrogate_model


def pos_features(
    height: int, width: int, harmonics: int, like: torch.Tensor
) -> torch.Tensor:
    """
    Return periodic sinusoidal position features of a grid.

    Args:
        height: Cells along the first axis.
        width: Cells along the second axis.
        harmonics: The number of harmonics along each axis.
        like: A tensor whose dtype and device the features take.

    Returns:
        The features, shape ``(1, 4 * harmonics, height, width)``. The count is 0 when
        ``harmonics`` is 0.
    """
    rows = torch.arange(height).to(like)[:, None].expand(height, width)
    columns = torch.arange(width).to(like)[None, :].expand(height, width)
    features = []
    for harmonic in range(1, harmonics + 1):
        for axis, size in ((columns, width), (rows, height)):
            angle = 2 * math.pi * harmonic * axis / size
            features += [angle.sin(), angle.cos()]
    if not features:
        return like.new_zeros((1, 0, height, width))
    return torch.stack(features)[None]


def unfold_periodic(x: torch.Tensor, radius: int) -> torch.Tensor:
    """
    Gather the periodic neighbours of every cell.

    Args:
        x: The field, shape ``(B, C, H, W)``.
        radius: The radius of the window, in cells. It must not exceed ``H`` or ``W``.

    Returns:
        The neighbours, shape ``(B, C, K, H, W)`` with ``K = (2 radius + 1) ** 2``. The
        offsets run row-major.
    """
    batch, channels, height, width = x.shape
    padded = F.pad(x, (radius, radius, radius, radius), mode="circular")
    columns = F.unfold(padded, kernel_size=2 * radius + 1)
    return columns.view(batch, channels, (2 * radius + 1) ** 2, height, width)


def fold_periodic(a: torch.Tensor, radius: int) -> torch.Tensor:
    """
    Sum what each cell receives: the transpose of :func:`unfold_periodic`.

    Args:
        a: The amounts, shape ``(B, C, K, H, W)``, with ``K = (2 radius + 1) ** 2``.
        radius: The radius of the window, in cells. It must not exceed ``H`` or ``W``.

    Returns:
        The sum that each cell receives, ``out[y] = sum_d a[y - d, d]``, shape
        ``(B, C, H, W)``.
    """
    batch, channels, window, height, width = a.shape
    out = F.fold(
        a.reshape(batch, channels * window, height * width),
        output_size=(height + 2 * radius, width + 2 * radius),
        kernel_size=2 * radius + 1,
    )
    out[:, :, radius : 2 * radius] += out[:, :, height + radius :]
    out[:, :, height : height + radius] += out[:, :, :radius]
    out[:, :, :, radius : 2 * radius] += out[:, :, :, width + radius :]
    out[:, :, :, width : width + radius] += out[:, :, :, :radius]
    return out[:, :, radius : radius + height, radius : radius + width]


class ObservableLift(nn.Module):
    """
    The map between observables and populations of an isothermal lattice.

    The observables are the density and the velocity, in this order. The populations are the
    second-order polynomial equilibrium of the observables. The map back takes the moments of
    the populations, so a lift followed by a projection returns the observables. The scales
    make the observables, and the populations of the hidden stream, of order one. They come
    from the reference velocity ``u_ref = Ma c_s`` alone and no statistic of the data
    enters.

    Args:
        lattice: The velocity set. It must be unshifted.
        speed: The reference velocity ``u_ref`` of the flow, in lattice units.

    Attributes:
        velocities: The lattice velocities, shape ``(Q, D)``. A buffer.
        weights: The lattice weights, shape ``(Q,)``. A buffer.
        projector: The projector onto the kernel of the moment map, shape ``(Q, Q)``.
            A buffer.
        sound_speed_sq: The squared reference sound speed of the lattice.
        speed: The reference velocity ``u_ref``.
        mach: The reference Mach number ``u_ref / c_s``.
    """

    velocities: torch.Tensor
    weights: torch.Tensor
    projector: torch.Tensor

    def __init__(self, lattice: Lattice, speed: float) -> None:
        super().__init__()
        velocities = lattice.velocities
        moments = torch.cat(
            [torch.ones_like(velocities[:, :1]), velocities], dim=1
        ).T  # (D + 1, Q): mass, then momentum
        projector = torch.eye(lattice.Q).to(moments) - moments.T @ torch.linalg.solve(
            moments @ moments.T, moments
        )
        self.register_buffer("velocities", velocities, persistent=False)
        self.register_buffer("weights", lattice.static_weights, persistent=False)
        self.register_buffer("projector", projector, persistent=False)
        self.sound_speed_sq = lattice.reference_sound_speed**2
        self.speed = speed
        self.mach = speed / lattice.reference_sound_speed

    def populations(self, observables: torch.Tensor) -> torch.Tensor:
        """
        Lift observables to their equilibrium populations.

        Args:
            observables: The density and the velocity, shape ``(B, 1 + D, *grid)``.

        Returns:
            The populations, shape ``(B, Q, *grid)``.
        """
        density, velocity = observables[:, :1], observables[:, 1:]
        cu = torch.einsum("qd,bd...->bq...", self.velocities.to(observables), velocity)
        usq = (velocity * velocity).sum(1, keepdim=True)
        w = self.weights.to(observables).reshape(1, -1, *([1] * (observables.ndim - 2)))
        cs2 = self.sound_speed_sq
        return w * density * (1 + cu / cs2 + cu**2 / (2 * cs2**2) - usq / (2 * cs2))

    def moments(self, populations: torch.Tensor) -> torch.Tensor:
        """
        Project populations to observables.

        Args:
            populations: The populations, shape ``(B, Q, *grid)``.

        Returns:
            The density and the velocity, shape ``(B, 1 + D, *grid)``.
        """
        density = populations.sum(1, keepdim=True)
        momentum = torch.einsum(
            "qd,bq...->bd...", self.velocities.to(populations), populations
        )
        return torch.cat([density, momentum / density], dim=1)

    def scale_observables(self, observables: torch.Tensor) -> torch.Tensor:
        """
        Measure the observables from rest in units of their fluctuation.

        Args:
            observables: The density and the velocity, shape ``(B, 1 + D, *grid)``.

        Returns:
            The density minus 1 over the squared Mach number, and the velocity over
            ``u_ref``.
        """
        density, velocity = observables[:, :1], observables[:, 1:]
        return torch.cat([(density - 1) / self.mach**2, velocity / self.speed], dim=1)

    def scale_populations(self, populations: torch.Tensor) -> torch.Tensor:
        """
        Measure the populations from rest in units of their fluctuation.

        Args:
            populations: The populations, shape ``(B, Q, *grid)``.

        Returns:
            ``(f / w - 1) / Ma`` for each population.
        """
        w = self.weights.to(populations).reshape(1, -1, *([1] * (populations.ndim - 2)))
        return (populations / w - 1) / self.mach


class _PeriodicBlock(nn.Module):
    """A pre-norm token block: a periodic ``3 x 3`` convolution, attention, an MLP."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.norm_conv = nn.LayerNorm(d_model)
        self.norm_attention = nn.LayerNorm(d_model)
        self.norm_mlp = nn.LayerNorm(d_model)
        self.conv = nn.Conv2d(d_model, d_model, 3, padding=1, padding_mode="circular")
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )
        self.n_heads = n_heads

    def forward(self, x: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
        batch, tokens, width = x.shape
        image = self.norm_conv(x).transpose(1, 2).reshape(batch, width, *grid)
        x = x + F.gelu(self.conv(image)).flatten(2).transpose(1, 2)
        q, k, v = (
            self.qkv(self.norm_attention(x))
            .view(batch, tokens, 3, self.n_heads, width // self.n_heads)
            .unbind(2)
        )
        attended = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )
        x = x + self.proj(attended.transpose(1, 2).reshape(batch, tokens, width))
        return x + self.mlp(self.norm_mlp(x))


class HiddenStream(nn.Module):
    """
    The hidden stream that both transformers share.

    It embeds the scaled observables, the scaled populations and the position features into
    tokens, one for each cell. It adds the scaled populations of the current layer
    before each block, so that the stream sees what the transport has done.

    Args:
        n_populations: The population count ``Q`` of the lattice.
        n_observables: The channel count of the observables, ``1 + D``.
        d_model: The width of a token.
        n_heads: The attention heads of each block.
        n_layers: The number of blocks.
        harmonics: The harmonics of the position features along each axis.

    Attributes:
        harmonics: The harmonics of the position features along each axis.
    """

    def __init__(
        self,
        *,
        n_populations: int,
        n_observables: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        harmonics: int,
    ) -> None:
        super().__init__()
        self.harmonics = harmonics
        self.embed = nn.Linear(n_observables + n_populations + 4 * harmonics, d_model)
        self.blocks = nn.ModuleList(
            _PeriodicBlock(d_model, n_heads) for _ in range(n_layers)
        )
        self.populations_in = nn.ModuleList(
            nn.Linear(n_populations, d_model) for _ in range(n_layers)
        )

    @property
    def dtype(self) -> torch.dtype:
        """The dtype of the parameters."""
        return self.embed.weight.dtype

    def tokens(
        self, scaled_observables: torch.Tensor, scaled_populations: torch.Tensor
    ) -> torch.Tensor:
        """
        Embed a frame into tokens.

        Args:
            scaled_observables: The scaled observables, shape ``(B, 1 + D, H, W)``.
            scaled_populations: The scaled populations, shape ``(B, Q, H, W)``.

        Returns:
            The tokens, shape ``(B, H * W, d_model)``.
        """
        position = pos_features(
            *scaled_observables.shape[-2:], self.harmonics, scaled_observables
        ).expand(scaled_observables.shape[0], -1, -1, -1)
        features = torch.cat([scaled_observables, scaled_populations, position], dim=1)
        return self.embed(features.flatten(2).transpose(1, 2))

    def block(
        self,
        layer: int,
        x: torch.Tensor,
        scaled_populations: torch.Tensor,
        grid: tuple[int, int],
    ) -> torch.Tensor:
        """
        Run one block on the tokens, after the populations have been added.

        Args:
            layer: The index of the block.
            x: The tokens, shape ``(B, H * W, d_model)``.
            scaled_populations: The scaled populations, shape ``(B, Q, H, W)``.
            grid: The grid, ``(H, W)``.

        Returns:
            The tokens after the block.
        """
        added = self.populations_in[layer](
            scaled_populations.flatten(2).transpose(1, 2)
        )
        return self.blocks[layer](x + added, grid)


class FluxTransport(nn.Module):
    """
    The transport of the populations between the cells of a window, in flux form.

    ``psi_i(x, d)`` is the signed amount of population ``i`` that moves from ``x`` to
    ``x + d`` over a periodic window. The new population is
    ``f_i(x) + sum_d psi_i(x - d, d) - sum_d psi_i(x, d)``, so the sum of each population
    over the grid does not change. ``psi_i(x, d) = f_i(x) g_i(x, d)`` where ``g`` is the
    ``tanh`` of attention logits between the token of ``x`` and the token of ``x + d``,
    plus a bias for each population and offset, times a gate that starts at zero. The
    map starts as the identity and has a gradient.

    Args:
        n_populations: The population count ``Q``.
        d_model: The width of the tokens that set the logits.
        key_dim: The width of the queries and the keys.
        radius: The radius of the window, in cells.
    """

    def __init__(
        self, *, n_populations: int, d_model: int, key_dim: int, radius: int
    ) -> None:
        super().__init__()
        self.radius = radius
        self.key_dim = key_dim
        self.query = nn.Linear(d_model, key_dim)
        self.key = nn.Linear(d_model, key_dim)
        self.bias = nn.Parameter(torch.zeros(n_populations, (2 * radius + 1) ** 2))
        self.gate = nn.Parameter(torch.zeros(n_populations, 1, 1, 1))

    def forward(self, populations: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """
        Move the populations.

        Args:
            populations: The populations, shape ``(B, Q, H, W)``, in the dtype of the
                carrier.
            hidden: The hidden stream as an image, shape ``(B, d_model, H, W)``, in the
                dtype of the parameters.

        Returns:
            The populations after the transport, in the dtype of *populations*.
        """
        queries = self.query(hidden.movedim(1, -1)).movedim(-1, 1)
        keys = unfold_periodic(
            self.key(hidden.movedim(1, -1)).movedim(-1, 1), self.radius
        )
        logits = torch.einsum("bchw,bckhw->bkhw", queries, keys)[:, None]
        logits = logits / math.sqrt(self.key_dim) + self.bias[None, :, :, None, None]
        weights = (torch.tanh(logits) * self.gate[None]).to(populations.dtype)
        flux = weights * populations[:, :, None]
        return populations + fold_periodic(flux, self.radius) - flux.sum(2)


def _collision_mlp(width: int, n_populations: int) -> nn.Sequential:
    """Return the MLP that gives a collision its gain, with its last layer at zero."""
    last = nn.Linear(width, n_populations)
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    return nn.Sequential(nn.Linear(width + n_populations, width), nn.GELU(), last)


class VanillaTransformerNet(nn.Module):
    """
    The hidden stream with a head that answers in the units of the output scale.

    The network reads the observables that the input map of the solver has represented. The
    stream embeds them as they are. The lifted populations that it also reads come from
    the physical observables, which the network recovers from the input map. The head starts
    at zero, so with the residual form the network starts as the identity. The network
    conserves nothing.

    Args:
        lift: The map between observables and populations, with their scales.
        stream: The hidden stream. The head takes its dtype.
        center: The centre of the input map, shape ``(1, 1 + D, 1, 1)``.
        scale: The scale of the input map, shape ``(1, 1 + D, 1, 1)``.
    """

    center: torch.Tensor
    scale: torch.Tensor

    def __init__(
        self,
        lift: ObservableLift,
        *,
        stream: HiddenStream,
        center: torch.Tensor,
        scale: torch.Tensor,
    ) -> None:
        super().__init__()
        self.lift = lift
        self.stream = stream
        self.register_buffer("center", center.clone(), persistent=False)
        self.register_buffer("scale", scale.clone(), persistent=False)
        self.head = nn.Linear(stream.embed.out_features, lift.velocities.shape[1] + 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.head.to(stream.dtype)

    def forward(self, represented: torch.Tensor) -> torch.Tensor:
        """
        Answer for the observables of one frame.

        Args:
            represented: The density and the velocity after the input map, shape
                ``(B, 1 + D, H, W)``.

        Returns:
            The answer in the units of the output scale, of the shape of the input and
            in the dtype of the stream.
        """
        grid = (represented.shape[-2], represented.shape[-1])
        dtype = self.stream.dtype
        observables = self.center + self.scale * represented
        populations = self.lift.scale_populations(self.lift.populations(observables))
        x = self.stream.tokens(represented.to(dtype), populations.to(dtype))
        for layer in range(len(self.stream.blocks)):
            x = self.stream.block(layer, x, populations.to(dtype), grid)
        return self.head(x).transpose(1, 2).reshape(represented.shape)


class KineticTransformerNet(nn.Module):
    """
    The conservative network: ``n_layers`` transports and one fewer collisions.

    Args:
        lift: The map between observables and populations, with their scales.
        stream: The hidden stream. The transports and the collisions take its dtype.
        key_dim: The width of the queries and the keys of the transport.
        radius: The radius of the transport window, in cells.

    Attributes:
        radius: The radius of the transport window, in cells.
    """

    def __init__(
        self,
        lift: ObservableLift,
        *,
        stream: HiddenStream,
        key_dim: int,
        radius: int,
    ) -> None:
        super().__init__()
        self.lift = lift
        self.stream = stream
        n_populations = lift.weights.shape[0]
        width = stream.embed.out_features
        self.radius = radius
        self.transports = nn.ModuleList(
            FluxTransport(
                n_populations=n_populations,
                d_model=width,
                key_dim=key_dim,
                radius=radius,
            )
            for _ in stream.blocks
        )
        self.collisions = nn.ModuleList(
            _collision_mlp(width, n_populations) for _ in stream.blocks[:-1]
        )
        self.transports.to(stream.dtype)
        self.collisions.to(stream.dtype)

    def forward(self, observables: torch.Tensor) -> torch.Tensor:
        """
        Advance the observables by one step, conserving their mass and momentum.

        Args:
            observables: The density and the velocity, shape ``(B, 1 + D, H, W)``, on a grid
                at least as large as the transport window.

        Returns:
            The observables one step later, of the same shape and dtype.

        Raises:
            ValueError: If the grid is smaller than the transport window.
        """
        batch = observables.shape[0]
        grid = (observables.shape[-2], observables.shape[-1])
        if min(grid) < self.radius:
            raise ValueError(
                f"the grid {grid} is smaller than the transport radius {self.radius}"
            )
        lift, stream = self.lift, self.stream
        populations = lift.populations(observables)
        x = stream.tokens(
            lift.scale_observables(observables).to(stream.dtype),
            lift.scale_populations(populations).to(stream.dtype),
        )
        weights = lift.weights.to(populations).reshape(1, -1, 1, 1)
        for layer, transport in enumerate(self.transports):
            scaled = lift.scale_populations(populations).to(stream.dtype)
            x = stream.block(layer, x, scaled, grid)
            populations = transport(
                populations, x.transpose(1, 2).reshape(batch, -1, *grid)
            )
            if layer == len(self.collisions):
                break
            scaled = lift.scale_populations(populations).to(stream.dtype)
            gain = self.collisions[layer](
                torch.cat([x, scaled.flatten(2).transpose(1, 2)], dim=-1)
            )
            change = gain.transpose(1, 2).reshape(populations.shape).to(populations)
            populations = populations + torch.einsum(
                "pq,bqhw->bphw",
                lift.projector.to(populations),
                change * weights * lift.mach,
            )
        return lift.moments(populations)


class _TransformerSurrogate(NetworkSurrogate):
    """
    The base of the two transformer surrogates: the checks and the feature dtype.

    The kinetic transformer gets the observables as the carrier stores them. It scales them
    itself, and its output is the next state, so the formulation around it is the identity.
    The vanilla transformer gets the observables after the input map of the solver, and its
    answer goes through the output scale and the form of the solver. The model config is
    the dump of a
    :class:`~neurde.config.components.surrogate.TransformerSurrogateModelConfig`.
    """

    @property
    @override
    def network_input_dtype(self) -> torch.dtype:
        """
        The dtype of the carrier.

        The network lifts, transports and projects in it, so that a conserved total is
        exact to the precision of the run.

        Returns:
            The dtype of the carrier.
        """
        return self.numeric.dtype

    def lift_of_the_observables(self) -> ObservableLift:
        """
        Return the lift of the case's observables, after checking the network.

        Returns:
            The lift. Its buffers have the dtype of the carrier.

        Raises:
            ValueError: If the model reads an obstacle field, or the solver has no
                lattice, or the lattice is shifted, or the state is not the density and
                the velocity in this order.
        """
        if self.input_obstacles:
            raise ValueError(
                f"{self.model_config['type']} lifts the observables and reads no obstacle "
                f"channel: drop obstacles={self.input_obstacles}"
            )
        lattice, physics = self.lattice, self.physics
        if lattice is None or physics is None:
            raise ValueError(
                f"{self.model_config['type']} lifts the observables to populations, so it "
                "needs the lattice and the physics of the case"
            )
        if lattice.is_shifted:
            raise ValueError(
                f"{self.model_config['type']} lifts with the polynomial equilibrium of "
                f"an unshifted lattice, and the {lattice.name} lattice is shifted"
            )
        mass = physics.populations.mass_observable
        names = [name for _, name, _ in self.state]
        if names != [mass, "velocity"]:
            raise ValueError(
                f"{self.model_config['type']} reads {[mass, 'velocity']} in this "
                f"order, got observables {names}"
            )
        return ObservableLift(lattice, float(self.model_config["physics_scale"]))

    def hidden_stream(self, lift: ObservableLift) -> HiddenStream:
        """
        Build the hidden stream in the dtype of the network.

        Args:
            lift: The lift, which gives the population and observable counts.

        Returns:
            The hidden stream.
        """
        config = self.model_config
        return HiddenStream(
            n_populations=lift.weights.shape[0],
            n_observables=lift.velocities.shape[1] + 1,
            d_model=int(config["d_model"]),
            n_heads=int(config["n_heads"]),
            n_layers=int(config["n_layers"]),
            harmonics=int(config["n_position_harmonics"]),
        ).to(dtype=self.network_compute_dtype)


@register_surrogate_model("transformer")
class VanillaTransformerSolver(_TransformerSurrogate):
    """
    The unconstrained transformer: one network call advances the observables one step.

    Args:
        model_config: The model config. The keys and their defaults are those of
            :class:`~neurde.config.components.surrogate.VanillaTransformerSurrogateModelConfig`.
        **kwargs: The keyword arguments of
            :class:`~neurde.solver.surrogate.network.NetworkSurrogate`, handed on
            unchanged.

    Raises:
        ValueError: If the case has no unshifted lattice, or the state is not the density
            and the velocity.
    """

    @override
    def build_network(self, *, in_channels: int, out_channels: int) -> nn.Module:
        del in_channels, out_channels
        lift = self.lift_of_the_observables()
        return VanillaTransformerNet(
            lift,
            stream=self.hidden_stream(lift),
            center=self.input_center,
            scale=self.input_scale,
        )

    @override
    def log_built(self) -> None:
        self.log_parameter_count("transformer", self.network)


@register_surrogate_model("kinetic_transformer")
class KineticTransformerSolver(_TransformerSurrogate):
    """
    The conservative kinetic transformer: one call advances the observables a step.

    The solver holds the network. The total mass and the total momentum of the grid are
    the same after the step as before, to the precision of the carrier.

    Args:
        model_config: The model config. The keys and their defaults are those of
            :class:`~neurde.config.components.surrogate.KineticTransformerSurrogateModelConfig`.
        **kwargs: The keyword arguments of
            :class:`~neurde.solver.surrogate.network.NetworkSurrogate`, handed on
            unchanged.

    Raises:
        ValueError: If the case has no unshifted lattice, or the state is not the density
            and the velocity.
    """

    @override
    def build_network(self, *, in_channels: int, out_channels: int) -> nn.Module:
        del in_channels, out_channels
        lift = self.lift_of_the_observables()
        config = self.model_config
        return KineticTransformerNet(
            lift,
            stream=self.hidden_stream(lift),
            key_dim=int(config["key_dim"]),
            radius=int(config["window_radius"]),
        )

    @override
    def log_built(self) -> None:
        self.log_parameter_count("kinetic transformer", self.network)


__all__ = [
    "FluxTransport",
    "HiddenStream",
    "KineticTransformerNet",
    "KineticTransformerSolver",
    "ObservableLift",
    "VanillaTransformerNet",
    "VanillaTransformerSolver",
    "fold_periodic",
    "pos_features",
    "unfold_periodic",
]
