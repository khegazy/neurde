# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define ``NetworkSurrogate``, a surrogate that is one network inside a formulation.

The formulation is everything around the network that does not depend on its
architecture. It is the state that the network reads, the window of earlier frames, the
representation of the channels, and the choice between predicting the next state
(``direct``) and predicting a correction to the extrapolated state (``residual``). A
model file supplies the network, and the padding that its architecture needs, and
nothing else.

The file is separate from ``solver.py`` because a surrogate need not be one network. A
surrogate that fills only ``predict`` stays a :class:`SurrogateSolver`. It is separate
from the model files because every architecture shares the formulation, and a baseline
that is a copy of it per architecture would differ in how it is fed and not in what it
learns. See ``docs/learned-closures/windowed-surrogates.qmd``.
"""

from __future__ import annotations

from math import comb
from typing import TYPE_CHECKING, Any, Self, override

import torch
import torch.utils.checkpoint as checkpoint
from torch.utils.flop_counter import FlopCounterMode

from neurde.fields import Fields
from neurde.fields.variables.lag import lag_label
from neurde.simulation.clock import advance_clock
from neurde.solver.surrogate.solver import SurrogateSolver

if TYPE_CHECKING:
    from torch import Tensor, nn

    from neurde.config.run_models import SolverRunConfig


class NetworkSurrogate(SurrogateSolver):
    """
    A surrogate that is one network, fed and read back by a shared formulation.

    A subclass implements :meth:`build_network`. It overrides :meth:`pad_input` and
    :meth:`crop_output` when its architecture needs a padded grid. The class does the
    rest: it assembles the window, represents the channels, runs the network, reads
    the output back and writes it into the carrier.

    The *state* of the network is the populations in ``dists``, then the observables in
    ``observables``, each with the channels it has. The network sees ``history`` frames
    of the state, centred and scaled by ``representation``. The frames are the current
    one and earlier ones, carried as ``<name>_lag<j>``. It predicts the populations and
    the observables in ``output_observables``. A ``direct`` network predicts them. A
    ``residual`` network predicts a correction to the polynomial extrapolation of the
    window. A ``tendency`` network predicts the rate of that correction, which the
    Courant number of the step scales.

    A step takes the time that the carrier's ``step_dt`` gives. The dataset fills it with
    the time between the recorded frames of the horizon, and the step consumes one entry
    for each accepted step. A carrier with no ``step_dt`` takes ``dt`` for every step,
    which is the fixed-step run. ``time_step`` replaces the schedule with one time.

    Args:
        run_cfg: The composed run config. Its model block is a
            :class:`~neurde.config.components.surrogate.NetworkSurrogateModelConfig`.
        **kwargs: The keyword arguments of :class:`SurrogateSolver`, handed on
            unchanged.

    Raises:
        ValueError: If ``channels`` differs from ``history`` times the state channels,
            or a representation describes another channel count, or the solver has no
            lattice for a representation that needs one.

    Attributes:
        network: The network. A subclass builds it.
        network_compute_dtype: The dtype of the network's parameters, ``torch.float32``.
        input_center: The centre of each state channel, shape ``(1, C, 1, 1)``.
            It is a buffer that a checkpoint does not keep.
        input_scale: The scale of each state channel, shape ``(1, C, 1, 1)``.
            It is a buffer that a checkpoint does not keep.
        output_center: The centre of each predicted channel. It is a buffer that a
            checkpoint does not keep.
        output_scale: The scale of each predicted channel. It is a buffer that a
            checkpoint does not keep.
        input_dists: The population labels of the state.
        input_observables: The observable labels of the state.
        input_obstacles: The obstacle fields that the network reads after the window,
            such as ``fluid_mask``. They are not lagged and not predicted.
        output_observables: The observable labels that the network predicts.
        output: What the network predicts: ``direct``, ``residual`` or ``tendency``.
        time_conditioned: Whether the network reads the Courant number of the step as a
            channel.
        log_time: Whether that channel holds the base-2 logarithm of the number.
        time_step: The time of every step, or ``None`` for the time of the schedule.
        channels: The input channel count, ``history`` times the state channels.
        in_channels: The channel count of the network input: ``channels``, one for each
            obstacle field and one for the time of the step when the network reads it.
        history: The number of frames in the input window.
        history_input: ``frames`` feeds every frame. Any other value feeds the newest
            frame and the differences of consecutive frames.
        history_scale: The factor on the frame differences.
        extrapolation_weights: The weights of the last frames in the extrapolated base
            state.
        state: The partition, the name and the channel count of each state entry. The
            populations come first.
        output_keys: The partition and the name of each predicted field.
        output_channels: The channel count of each predicted field.
    """

    network: nn.Module
    input_center: Tensor
    input_scale: Tensor
    output_center: Tensor
    output_scale: Tensor

    # `kwargs` are SurrogateSolver's own keyword arguments, handed on unchanged.
    def __init__(
        self,
        run_cfg: SolverRunConfig,
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        super().__init__(run_cfg, **kwargs)
        model_config = self.model_config
        self.input_dists = list(model_config.get("dists") or [])
        self.input_observables = list(model_config.get("observables") or [])
        self.input_obstacles = list(model_config.get("obstacles") or [])
        self.output_observables = list(model_config.get("output_observables") or [])
        self.output = model_config["output"]
        self.time_conditioned = model_config.get("time_conditioning") in (
            "channel",
            "log_channel",
        )
        self.log_time = model_config.get("time_conditioning") == "log_channel"
        self.time_step = model_config.get("time_step")
        self.channels = int(model_config["channels"])
        self.history = int(model_config.get("history", 1))
        self.history_input = model_config.get("history_input", "frames")
        self.history_scale = float(model_config.get("history_scale", 1.0))
        order = int(model_config.get("extrapolation_order", 0))
        # x_{t+1} extrapolated through the last order + 1 frames: sum_j (-1)^(j+1) C(order+1, j) x_{t+1-j}
        self.extrapolation_weights = [
            (-1) ** (lag + 1) * comb(order + 1, lag) for lag in range(1, order + 2)
        ]

        # (partition, name, channels) of what the network sees, populations first.
        self.state: list[tuple[str, str, int]] = [
            (
                "dists",
                name,
                self._dist_channel_count(name),
            )
            for name in self.input_dists
        ] + [
            ("observables", name, self._observable_channel_count(name))
            for name in self.input_observables
        ]
        n_state = sum(channels for _, _, channels in self.state)
        if self.history * n_state != self.channels:
            raise ValueError(
                f"channels={self.channels} but history={self.history} x "
                f"(dists + observables) is {self.history * n_state}"
            )
        self.output_keys = [("dists", name) for name in self.input_dists] + [
            ("observables", name) for name in self.output_observables
        ]
        channels_of = {(part, name): n for part, name, n in self.state}
        self.output_channels = [channels_of[key] for key in self.output_keys]

        center, scale = self._input_constants(n_state)
        self.register_buffer("input_center", center, persistent=False)
        self.register_buffer("input_scale", scale, persistent=False)
        self.register_buffer(
            "output_center", self._output_slices(center), persistent=False
        )
        self.register_buffer(
            "output_scale", self._output_constants(scale), persistent=False
        )

        self.in_channels = (
            self.channels + len(self.input_obstacles) + int(self.time_conditioned)
        )
        self.network_compute_dtype = torch.float32
        self.network = self.build_network(
            in_channels=self.in_channels,
            out_channels=sum(self.output_channels),
        ).to(device=self.numeric.device)

    @property
    def network_input_dtype(self) -> torch.dtype:
        """
        The dtype of the features that the network receives.

        The default is the dtype of its parameters. A network that keeps a quantity
        exact in the precision of the carrier overrides it, so that the features reach
        that network without a cast to ``torch.float32``.

        Returns:
            The dtype.
        """
        return self.network_compute_dtype

    def network_forward_flops(self, grid: tuple[int, ...]) -> int:
        """
        Count the FLOPs of one forward pass of the network on one sample.

        The count runs the network once on zeros of the shape that :meth:`predict` gives
        it, under ``torch.utils.flop_counter.FlopCounterMode``. The mode counts the
        matrix products, convolutions and attention of any architecture. It does not
        count pointwise operations.

        Args:
            grid: The number of cells along each spatial axis.

        Returns:
            The FLOPs of one forward pass, with one multiply-add as two FLOPs.
        """
        features = torch.zeros(
            1,
            self.in_channels,
            *grid,
            dtype=self.network_input_dtype,
            device=self.numeric.device,
        )
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            self.network(self.pad_input(features))
        return counter.get_total_flops()

    def build_network(self, *, in_channels: int, out_channels: int) -> nn.Module:
        """
        Build the network, in ``torch.float32``.

        The network maps a tensor of shape ``(B, in_channels, *grid)`` to one of shape
        ``(B, out_channels, *grid)``. The method reads its architecture from
        ``self.model_config``.

        Args:
            in_channels: The channel count of the window features, and one more when the
                network reads the time of its step.
            out_channels: The channel count of the predicted fields.

        Returns:
            The network.

        Raises:
            NotImplementedError: Always. Each architecture implements it.
        """
        raise NotImplementedError

    def pad_input(self, features: Tensor) -> Tensor:
        """
        Pad the window features for the network.

        The default pads nothing. :meth:`crop_output` undoes what this method does.

        Args:
            features: The window features, shape ``(B, C, ...)``.

        Returns:
            The padded features.
        """
        return features

    def crop_output(self, output: Tensor, height: int, width: int) -> Tensor:
        """
        Crop the output of the network to the size of the features before the padding.

        Args:
            output: The output of the network on the padded features.
            height: The size of the features along the second last axis before the
                padding.
            width: The size of the features along the last axis before the padding.

        Returns:
            The output on the original grid.
        """
        del height, width
        return output

    # nn.Module.to takes a device, a dtype, a tensor or keywords: forwarded unchanged.
    def to(
        self,
        *args: Any,  # noqa: ANN401
        **kwargs: Any,  # noqa: ANN401
    ) -> Self:
        """
        Move or cast the module and keep the network in ``torch.float32``.

        The call forwards its arguments to ``nn.Module.to``. A dtype cast leaves the
        network alone, because a Fourier layer holds complex weights that a real dtype
        would truncate. A device move still reaches it.

        Args:
            *args: The positional arguments of ``nn.Module.to``.
            **kwargs: The keyword arguments of ``nn.Module.to``.

        Returns:
            The module.
        """
        device, dtype, non_blocking, _convert_to_format = torch._C._nn._parse_to(
            *args, **kwargs
        )
        network = self._modules.get("network")
        if network is not None and dtype is not None:
            del self._modules["network"]
            try:
                result = super().to(*args, **kwargs)
            finally:
                self.add_module("network", network)
            if device is not None:
                network.to(device=device, non_blocking=non_blocking)
            return result
        return super().to(*args, **kwargs)

    def _output_slices(self, stacked: Tensor) -> Tensor:
        """
        Return the channels of *stacked* that the network predicts, in order.

        Args:
            stacked: The state, shape ``(B, n_state, ...)``.

        Returns:
            The predicted channels.
        """
        starts: dict[tuple[str, str], int] = {}
        start = 0
        for part, name, channels in self.state:
            starts[(part, name)] = start
            start += channels
        return torch.cat(
            [
                stacked[:, starts[key] : starts[key] + channels]
                for key, channels in zip(self.output_keys, self.output_channels)
            ],
            dim=1,
        )

    def _input_constants(self, n_channels: int) -> tuple[Tensor, Tensor]:
        """
        Return the per-channel ``(center, scale)`` of the network input.

        The state is what the network sees. The constants broadcast over
        ``(B, C, ...)``. The ``raw`` kind uses center 0 and scale 1. The ``zscore`` kind
        takes them from the config. The other kinds use the rest state of each input.

        The ``physics`` kind measures every channel from the rest state. The reference
        density is 1 in solver units. The unit of measure is the reference velocity
        ``u``, which ``physics_scale`` sets. A population ``f_i`` is measured from
        ``w_i`` in units of ``sqrt(w_i) u``. The density is measured from 1 in units of
        ``(u / c_s)^2``, the Mach number squared of a flow at ``u``. The velocity is
        measured from 0 in units of ``u``.

        Args:
            n_channels: The channel count of the state.

        Returns:
            The centre and the scale, each of shape ``(1, n_channels, 1, 1)``.

        Raises:
            ValueError: If the kind describes a channel count other than *n_channels*.
        """
        numeric = self.numeric
        spec = self.model_config["representation"]["input"]
        mode = spec["kind"]
        if mode == "raw":
            center, scale = numeric.zeros((n_channels,)), numeric.ones((n_channels,))
        elif mode == "zscore":
            center = numeric.tensor(spec["mean"])
            scale = numeric.tensor(spec["std"])
        else:
            references = [
                self._rest_reference(part, name, channels, mode)
                for part, name, channels in self.state
            ]
            center = torch.cat([c for c, _ in references])
            scale = torch.cat([s for _, s in references])
        if center.shape != (n_channels,):
            raise ValueError(
                f"input kind {mode} describes {center.shape[0]} channels; "
                f"the network's state has {n_channels} ({self.state})"
            )
        return center.reshape(1, -1, 1, 1), scale.reshape(1, -1, 1, 1)

    def _output_constants(self, input_scale: Tensor) -> Tensor:
        """
        Return the per-channel scale that multiplies the network output.

        Args:
            input_scale: The scale of the input map, shape ``(1, C, 1, 1)``.

        Returns:
            The scale of each predicted channel, shape ``(1, n_out, 1, 1)``.

        Raises:
            ValueError: If an ``increment`` scale describes another channel count than
                the network predicts.
        """
        numeric = self.numeric
        spec = self.model_config["representation"]["output"]
        n_out = sum(self.output_channels)
        match spec["kind"]:
            case "input":
                return self._output_slices(input_scale)
            case "none":
                return numeric.ones((1, n_out, 1, 1))
            case "physics":
                scale = torch.cat(
                    [
                        self._rest_reference(part, name, channels, "physics")[1]
                        for part, name, channels in self.state
                    ]
                )
                return self._output_slices(scale.reshape(1, -1, 1, 1))
            case _:
                scale = numeric.tensor(spec["std"])
                if scale.shape != (n_out,):
                    raise ValueError(
                        f"output kind increment describes {scale.shape[0]} channels; "
                        f"the network predicts {n_out} ({self.output_keys})"
                    )
                return scale.reshape(1, -1, 1, 1)

    def _rest_reference(
        self, partition: str, name: str, channels: int, mode: str
    ) -> tuple[Tensor, Tensor]:
        """
        Return the ``(center, scale)`` of one input from the rest state.

        Args:
            partition: The partition of the input, ``dists`` or ``observables``.
            name: The name of the input.
            channels: The channel count of the input.
            mode: The kind, ``center`` or ``physics``.

        Returns:
            The centre and the scale, each of length *channels*.

        Raises:
            ValueError: If the solver has no lattice, or the observable has no rest
                state.
        """
        numeric = self.numeric
        if self.lattice is None:
            raise ValueError(f"input kind {mode} needs a lattice")
        physical = mode == "physics"
        speed = self.model_config["physics_scale"] if physical else 1.0
        if partition == "dists":
            rest = numeric.tensor(self.lattice.static_weights)
            return rest, rest.sqrt() * speed if physical else numeric.ones((channels,))
        if name == "density":
            ratio = speed / self.lattice.reference_sound_speed if physical else 1.0
            return numeric.ones((channels,)), numeric.full((channels,), ratio**2)
        if name == "velocity":
            return numeric.zeros((channels,)), numeric.full((channels,), speed)
        raise ValueError(f"kind {mode} has no rest state for {name!r}")

    def _dist_channel_count(self, name: str) -> int:
        if name in {"F", "G", "H", "Heq"} or name.endswith("eq"):
            q = self.model_config.get("lattice_q")
            if q is not None:
                return int(q)
            return 9
        raise ValueError(
            f"a network surrogate does not infer channels for dist {name!r}"
        )

    def _observable_channel_count(self, name: str) -> int:
        from neurde.fields.variables.spec import observable_label_channels

        context = self.context
        dimension = context.grid.D
        return observable_label_channels(
            name,
            spatial_dim=dimension,
            declared=context.physics_cls.variables(dimension),
        )

    def ensure_rollout_time_observables(self, fields: Fields) -> None:
        """
        Start a rollout and fill the input window where it is missing.

        The initial condition may lack earlier frames. The method repeats it there. When
        ``time_step`` is set, the method replaces the schedule of the carrier with that
        one time.

        Args:
            fields: The carrier of the rollout.
        """
        self._fill_missing_lags(fields)
        super().ensure_rollout_time_observables(fields)
        if self.time_step is not None:
            observables = fields.observables
            batch = self.window(fields)[0].shape[0]
            start = torch.as_tensor(observables["time"]).reshape(-1, 1).expand(batch, 1)
            index = (
                torch.as_tensor(observables["time_index"])
                .reshape(-1, 1)
                .expand(batch, 1)
            )
            observables["horizon_time"] = torch.cat(
                [start, start + self.time_step], dim=1
            )
            observables["horizon_index"] = torch.cat([index, index + 1], dim=1)

    def _fill_missing_lags(self, fields: Fields) -> None:
        for partition, name, _ in self.state:
            store = getattr(fields, partition)
            for lag in range(1, self.history):
                if lag_label(name, lag) not in store:
                    store[lag_label(name, lag)] = store[name].clone()

    def window(self, fields: Fields) -> list[Tensor]:
        """
        Return the state at the current step and at each earlier window frame.

        The method fills the earlier frames that the carrier lacks with the current one.

        Args:
            fields: The carrier of the step.

        Returns:
            The state of each frame, newest first. Each has shape ``(B, n_state, ...)``.
        """
        self._fill_missing_lags(fields)
        return [
            torch.cat(
                [
                    getattr(fields, partition)[
                        name if lag == 0 else lag_label(name, lag)
                    ]
                    for partition, name, _ in self.state
                ],
                dim=1,
            )
            for lag in range(self.history)
        ]

    def window_features(self, frames: list[Tensor]) -> Tensor:
        """
        Build the network input from the frames of the window.

        The frames are normalized with the input map. With
        ``history_input`` set to ``frames`` the input is all of them, concatenated along
        the channel dimension. With any other value it is the newest frame, then the
        differences of consecutive frames scaled by ``history_scale``. The differences
        are formed in the dtype of the carrier.

        Args:
            frames: The state at each frame of the window, newest first. Each has shape
                ``(B, n_state, ...)``.

        Returns:
            The input, in the dtype of the carrier.
        """
        represented = [
            (frame - self.input_center) / self.input_scale for frame in frames
        ]
        if self.history_input == "frames":
            return torch.cat(represented, dim=1)
        # Differences are formed in the carrier's dtype: consecutive frames of a slow
        # flow agree to float32 resolution, so a float32 subtraction would be noise.
        differences = [
            (newer - older) * self.history_scale
            for newer, older in zip(represented[:-1], represented[1:])
        ]
        return torch.cat([represented[0], *differences], dim=1)

    def append_obstacles(self, features: Tensor, fields: Fields) -> Tensor:
        """
        Append the obstacle fields that the network reads to its input, as channels.

        The fields are not normalized. A mask is ``0`` or ``1``, and the network reads it
        as it is. The channels take the dtype, the batch and the spatial shape of
        *features*, so one mask serves every sample of the batch.

        Args:
            features: The window features, shape ``(B, channels, ...)``.
            fields: The carrier of the step.

        Returns:
            *features* with one channel for each name of ``input_obstacles``, after the
            window. *features* itself when the network reads none.

        Raises:
            ValueError: If the carrier holds no field of one of the names.
        """
        if not self.input_obstacles:
            return features
        missing = [
            name for name in self.input_obstacles if name not in fields.obstacles
        ]
        if missing:
            raise ValueError(
                f"the model reads the obstacle fields {missing} and the carrier holds "
                f"{sorted(fields.obstacles)}: a dataset supplies them as "
                "`input_obstacles`"
            )
        return torch.cat(
            [
                features,
                *(
                    fields.obstacles[name]
                    .to(dtype=features.dtype)
                    .expand(features.shape[0], -1, *features.shape[2:])
                    for name in self.input_obstacles
                ),
            ],
            dim=1,
        )

    def horizon_step(self, fields: Fields) -> tuple[Tensor, Tensor] | None:
        """
        Return the time and the solver steps of the step ahead.

        The carrier holds the clock of the horizon as two tables, ``horizon_time`` and
        ``horizon_index``. The state is at the frame whose step count is the last one that
        does not pass ``time_index``. A state past the last frame takes the last interval,
        so a rollout beyond the data repeats it.

        Args:
            fields: The carrier of the step.

        Returns:
            The time and the step count of the step ahead, each of shape ``(B,)``. ``None``
            when the carrier holds no tables, which is a run of fixed steps.
        """
        observables = fields.observables
        if "horizon_time" not in observables:
            return None
        times, index = observables["horizon_time"], observables["horizon_index"]
        state = torch.as_tensor(observables["time_index"], device=index.device)
        here = ((index <= state.reshape(-1, 1)).sum(dim=1) - 1).clamp(
            0, index.shape[1] - 2
        )
        there = here + 1
        return (
            (times.gather(1, there[:, None]) - times.gather(1, here[:, None])).squeeze(
                1
            ),
            (index.gather(1, there[:, None]) - index.gather(1, here[:, None])).squeeze(
                1
            ),
        )

    def step_interval(self, fields: Fields, *, batch: int) -> Tensor:
        """
        Return the time of the step ahead, for each sample.

        The time is the one that the tables of the horizon give. A carrier with no tables
        takes the ``dt`` of the run.

        Args:
            fields: The carrier of the step.
            batch: The number of samples.

        Returns:
            The time of the step, shape ``(batch,)``, in the units of the carrier.
        """
        step = self.horizon_step(fields)
        if step is None:
            return self.numeric.full((batch,), float(fields.observables["dt"]))
        return step[0].to(self.numeric.dtype)

    def courant(self, fields: Fields, *, batch: int) -> Tensor:
        """
        Return the Courant number of the step ahead, for each sample.

        The number is ``step_dt * c / dx``: the distance that the reference speed ``c``
        of the velocity set covers in the time of the step, in cells. It comes from the
        case and the pair of frames, and no statistic of the data enters.

        Args:
            fields: The carrier of the step.
            batch: The number of samples.

        Returns:
            The number, shape ``(batch, 1, 1, 1)``. One for every spatial axis.

        Raises:
            ValueError: If the solver has no lattice, so no reference speed.
        """
        if self.lattice is None:
            raise ValueError("a Courant number needs the reference speed of a lattice")
        interval = self.step_interval(fields, batch=batch)
        scale = self.lattice.reference_sound_speed / self.context.grid.dx
        return (interval * scale).reshape(-1, 1, 1, 1)

    @override
    def trial(self, fields: Fields) -> tuple[bool, Fields]:
        fields = self.predict(fields)
        self._finalize_step_observables(fields)
        self._advance_clock_past_the_step(fields)
        return True, fields

    def _advance_clock_past_the_step(self, fields: Fields) -> None:
        """
        Move the clock by what the step took beyond ``dt``.

        The loop advances the clock by ``dt`` and by one step after the trial. A step
        between the frames of the horizon moves it by the time and the solver steps that
        lie between them, less those. Without tables a block of ``block_size`` solver steps
        moves it by the other ``block_size - 1`` of them.
        """
        observables = fields.observables
        step = self.horizon_step(fields)
        if step is None:
            for _ in range(self.block_size - 1):
                advance_clock(observables)
            return
        time, steps = step
        now = observables["time_index"]
        observables["time"] = (
            observables["time"] + time.to(observables["time"].dtype) - observables["dt"]
        )
        observables["time_index"] = (
            now
            + (steps.reshape(now.shape) if isinstance(now, torch.Tensor) else steps)
            - 1
        )

    def predict(self, fields: Fields) -> Fields:
        """
        Predict the next state of the carrier from the window.

        The method builds the window features. The network runs on them, padded by :meth:`pad_input` and with gradient
        checkpointing in training. The output scale multiplies the output, and the
        Courant number of the step does as well for a ``tendency`` network. The method
        adds the extrapolated state when the network is ``residual`` or ``tendency``, and
        the output centre when it is ``direct``. It writes the result into *fields* and
        moves the window back by one frame.

        Args:
            fields: The carrier of the step.

        Returns:
            The carrier, with the predicted fields.
        """
        frames = self.window(fields)
        features = self.window_features(frames).to(dtype=self.network_input_dtype)
        features = self.append_obstacles(features, fields)
        courant = self.courant(fields, batch=features.shape[0])
        if self.time_conditioned:
            signal = torch.log2(courant) if self.log_time else courant
            features = torch.cat(
                [
                    features,
                    signal.to(features.dtype).expand(-1, 1, *features.shape[2:]),
                ],
                dim=1,
            )
        height, width = features.shape[-2:]
        padded = self.pad_input(features)
        if self.training:
            output = checkpoint.checkpoint(self.network, padded, use_reentrant=False)
        else:
            output = self.network(padded)
        output = self.crop_output(output, height, width)

        delta = output.to(dtype=self.numeric.dtype) * self.output_scale
        if self.output == "tendency":
            delta = delta * courant
        base = (
            self.output_center
            if self.output == "direct"
            else self._output_slices(
                sum(w * frame for w, frame in zip(self.extrapolation_weights, frames))
            )
        )
        # The window moves back one frame, the current one becoming the first earlier one.
        for partition, name, _ in self.state:
            store = getattr(fields, partition)
            for lag in range(self.history - 1, 0, -1):
                store[lag_label(name, lag)] = (
                    store[name] if lag == 1 else store[lag_label(name, lag - 1)]
                )
        split = torch.split(delta, self.output_channels, dim=1)
        bases = torch.split(base, self.output_channels, dim=1)
        for (partition, name), predicted, start in zip(self.output_keys, split, bases):
            getattr(fields, partition)[name] = start + predicted
        return fields


__all__ = ["NetworkSurrogate"]
