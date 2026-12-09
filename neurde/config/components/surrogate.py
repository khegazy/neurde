# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the surrogate architecture configs and the SURROGATE_MODEL_CONFIGS registry.

The configs set the architecture of a ``solver.type: surrogate`` run. A network that a
project adds registers its config in ``SURROGATE_MODEL_CONFIGS`` beside its class in
``register_surrogate_model``. This file is separate because SurrogateSolverConfig embeds
the block and :mod:`neurde.data.dataset_kwargs` reads the block-CNN settings.
"""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    SerializeAsAny,
    field_validator,
    model_validator,
)

from neurde.config.variants import Variants

CONV_SPATIAL_AXES = 2
"""The number of spatial axes that the convolutional surrogates convolve
(``nn.Conv2d``)."""


class SurrogateModelConfigBase(BaseModel):
    """
    The fields that every surrogate architecture config has: its tag and its window.

    Compose adds ``n_dim`` to the block. When the block does not state them, it adds
    ``channels``, ``observables`` and ``output_variables`` too. A model with
    ``extra="forbid"`` declares the fields it takes from them.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: str
    """Which network: the tag of the surrogate class that reads the block."""
    # The solver steps that one network call advances. Training spaces the dataset
    # frames by it when it exceeds 1. The solver refuses a value below 1.
    block_size: int = Field(default=1, ge=1)
    time_step: float | None = Field(default=None, gt=0)
    """
    The time of each step, in the time unit of the case.

    ``None`` takes the time between the recorded frames of the data, as the dataset
    reports it for each step, and the time step of the run when there is no such data.
    A number makes every step take that time, whatever the data says.
    """
    history: int = Field(default=1, ge=1)
    """
    The input window.

    It holds the current frame and ``history - 1`` earlier ones of every input
    population and observable, ``input_history_stride`` steps apart in the dataset. The
    dataset of a training or evaluation run reads the window from this field.
    """


SURROGATE_MODEL_CONFIGS = Variants("surrogate model", SurrogateModelConfigBase)
"""The architectures of ``solver.model`` by ``type``: a network registers its own."""


class InputMap(BaseModel):
    """
    The centre and the scale that the network divides its input by.

    The network reads ``(x - mu) / sigma_in`` for every frame of its window. The kind
    sets ``mu`` and ``sigma_in`` for each channel:

    - ``raw``: ``mu = 0`` and ``sigma_in = 1``, as stored.
    - ``center``: ``mu`` is the rest state ``w_i`` of a population, 1 for the density and
      0 for the velocity, and ``sigma_in = 1``.
    - ``zscore``: ``mean`` and ``std`` of each channel, from data statistics.
    - ``physics``: ``(F - w_i) / (sqrt(w_i) * physics_scale)`` for a population, with
      the density and the velocity measured from rest in units of the Mach number
      squared and of ``physics_scale``. The conserved moments are then mutually
      orthogonal directions of the channel space, and nothing about the data enters
      the scaling.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Which centre and scale the input takes; the class docstring lists the four.
    kind: Literal["raw", "center", "zscore", "physics"] = "raw"
    mean: tuple[float, ...] | None = None
    """Per-channel mean of the state (``zscore`` only)."""
    std: tuple[float, ...] | None = None
    """Per-channel standard deviation of the state (``zscore`` only)."""

    @model_validator(mode="after")
    def _a_zscore_has_its_statistics(self) -> Self:
        if self.kind == "zscore":
            if self.mean is None or self.std is None:
                raise ValueError("input kind zscore needs mean and std")
            if len(self.mean) != len(self.std):
                raise ValueError("mean and std differ in length")
        elif self.mean is not None or self.std is not None:
            raise ValueError(
                f"mean and std belong to input kind zscore, not {self.kind}"
            )
        return self


class OutputScale(BaseModel):
    """
    The scale ``sigma_out`` that multiplies the network output before it is read back.

    The prediction is ``base + sigma_out * y``. The ``output`` form of the network sets
    the base. The kind sets ``sigma_out`` for each predicted channel:

    - ``input``: the scale of the input map, so the input and the output share it.
    - ``physics``: the ``physics`` scale of the input map, whatever the input map is.
    - ``increment``: ``std``, the rms of what the network is asked to output (the next
      state less the base) over the training data, so that ``y`` has unit size.
    - ``none``: 1.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Which scale the output takes; the class docstring lists the four.
    kind: Literal["input", "physics", "increment", "none"] = "input"
    std: tuple[float, ...] | None = None
    """Per-channel rms of the target of the network (``increment`` only)."""

    @model_validator(mode="after")
    def _an_increment_has_its_statistic(self) -> Self:
        if (self.kind == "increment") != (self.std is not None):
            raise ValueError("std belongs to output kind increment, and it needs it")
        return self


class Representation(BaseModel):
    """
    The renormalization of a step network: the scale in and the scale out.

    The two are independent, so a run can hold one fixed and change the other.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # The centre and the scale of the network input.
    input: InputMap = Field(default_factory=InputMap)
    # The scale of the network output.
    output: OutputScale = Field(default_factory=OutputScale)


class NetworkSurrogateModelConfig(SurrogateModelConfigBase):
    """
    The settings that every network surrogate shares: what it reads and how it predicts.

    A network surrogate is one network inside a fixed formulation. The formulation is the
    state that the network reads, the window of earlier frames, the representation of the
    channels, and whether the network predicts the next state or a correction to it. The
    architecture of the network is the business of the model config that extends this one.

    Compose adds ``n_dim`` to the block. When the block does not state them, it adds
    ``channels``, ``observables`` and ``output_variables`` too.
    """

    # The number of spatial axes. Compose sets it from
    # ``case.discretization.spatial.grid`` when it is unset.
    n_dim: int
    # The input channel count, ``history`` times the channels of ``dists`` and
    # ``observables``. The solver refuses a mismatch. Compose derives it when it is
    # unset.
    channels: int
    # The population labels that the network reads and predicts. An empty list gives the
    # macroscopic surrogate.
    dists: list[str] = Field(default_factory=list)
    # The observable labels that the network reads, after the populations of ``dists``.
    # Compose sets them to the output variables of the physics when it is given neither
    # ``observables`` nor ``channels``.
    observables: list[str] = Field(default_factory=list)
    # The derived variables that a calculator computes from the prediction, such as
    # ``vorticity``. ``None`` asks for none. Compose fills it when ``observables`` is
    # unset.
    output_variables: list[str] | None = None
    # The obstacle fields that the network reads as extra input channels, after the
    # window. ``fluid_mask`` is 1 in a fluid cell and 0 in a cell that an obstacle
    # covers. A field is not lagged and not predicted. Compose adds it to the
    # ``input_obstacles`` of the dataset. An empty list gives a network that reads no
    # geometry.
    obstacles: list[Literal["fluid_mask"]] = Field(default_factory=list)
    # The velocity count ``Q`` of the lattice, which is the channel count of each
    # population in ``dists``. Compose sets it from ``case.lattice``. ``None`` means 9.
    lattice_q: int | None = None
    output_observables: list[str] = Field(default_factory=list)
    """
    The observables among ``observables`` whose next value the network predicts.

    The network always predicts the populations in ``dists``. When the block leaves this
    out, it takes every observable if ``dists`` is empty and none otherwise, because the
    macroscopic projection of the predicted populations recomputes the observables.
    """
    output: Literal["direct", "residual", "tendency"] = "residual"
    """
    What the network predicts.

    ``direct`` is the next state. ``residual`` is a correction to the extrapolation of
    the window, and to the current frame at ``extrapolation_order`` 0. ``tendency`` is
    the rate of that correction: the correction is the network output times the Courant
    number of the step, ``step_dt * c / dx``, so the same network serves steps of
    different times. A residual suits a step that moves the state little, so it is the
    default. An architecture sets its own default.
    """
    time_conditioning: Literal["none", "channel", "log_channel"] = "none"
    """
    Whether the network reads the time of its step.

    ``channel`` appends the Courant number of the step, ``step_dt * c / dx``, as one
    more constant channel of the input. The number comes from the case alone: ``c`` is
    the reference speed of the velocity set and ``dx`` is the cell size. ``log_channel``
    appends the base-2 logarithm of that number, so that a jump of twice the length is
    one more unit of the channel.
    """
    history_input: Literal["frames", "differences"] = "frames"
    """
    How the window enters the network.

    ``frames`` feeds the window as it is. ``differences`` feeds the current frame and
    the successive differences ``X_{t-j+1} - X_{t-j}`` times ``history_scale``.
    """
    # The factor on the successive differences when ``history_input`` is
    # ``differences``. It has no effect with ``frames``.
    history_scale: float = Field(default=1.0, gt=0)
    extrapolation_order: int = Field(default=0, ge=0)
    """
    The order of the polynomial extrapolation of the window that a residual corrects.

    The network learns a correction to the polynomial extrapolation of the window, and
    not to the current frame. Order 0 is the current frame. Order 1 is the linear
    extrapolation ``2 x_t - x_{t-1}``. Order 2 is the quadratic
    ``3 x_t - 3 x_{t-1} + x_{t-2}``. This is the backward binomial rule, which is exact
    for a polynomial of that degree. It needs ``history`` of at least
    ``extrapolation_order + 1`` frames. A ``direct`` network has no base to extrapolate,
    so it refuses an order above 0. The rule takes the frames of the window to be equally
    spaced in time. It is approximate for a rollout whose step is not constant.
    """
    representation: Representation = Field(default_factory=Representation)
    """
    How the channels enter the network and how its output is scaled back.

    ``input`` is the :class:`InputMap` and ``output`` the :class:`OutputScale`. Each
    population and observable is centred on the centre of the input map. A ``direct``
    network is read back from that centre and a ``residual`` one from the extrapolated
    state, so the map from the window to the next state does not depend on the choice.
    """
    physics_scale: float | None = Field(default=None, gt=0)
    """
    The size of the deviation of a population from rest, in units of its weight.

    It is the reference velocity of the problem in lattice units, ``Ma * c_s``. The
    ``physics`` input map and the ``physics`` output scale read it, and so do the
    transformers.
    """

    @model_validator(mode="before")
    @classmethod
    def _outputs_default_from_the_state(cls, data: object) -> object:
        if isinstance(data, dict) and "output_observables" not in data:
            predicted = [] if data.get("dists") else data.get("observables") or []
            return {**data, "output_observables": list(predicted)}
        return data

    @model_validator(mode="after")
    def _the_formulation_has_what_it_needs(self) -> Self:
        physical = "physics" in (
            self.representation.input.kind,
            self.representation.output.kind,
        )
        if physical and self.physics_scale is None:
            raise ValueError("a physics representation needs physics_scale")
        if self.history <= self.extrapolation_order:
            raise ValueError(
                f"extrapolation_order {self.extrapolation_order} needs history of at "
                f"least {self.extrapolation_order + 1}, got {self.history}"
            )
        if self.output == "direct" and self.extrapolation_order > 0:
            raise ValueError(
                f"extrapolation_order {self.extrapolation_order} corrects an "
                "extrapolated state, and a direct network has none: use "
                "output=residual"
            )
        if unknown := set(self.output_observables) - set(self.observables):
            raise ValueError(f"output_observables {sorted(unknown)} are not inputs")
        if not self.dists and not self.output_observables:
            raise ValueError(
                "the network predicts nothing: no dists, no output_observables"
            )
        return self


@SURROGATE_MODEL_CONFIGS.register
class FNOSurrogateModelConfig(NetworkSurrogateModelConfig):
    """The Fourier neural operator architecture for ``solver.type: surrogate``."""

    # The tag that selects this architecture in ``SURROGATE_MODEL_CONFIGS``.
    type: Literal["fno"] = "fno"
    # The network predicts the next state, as the neural operator papers do.
    output: Literal["direct", "residual", "tendency"] = "direct"
    # The Fourier modes that the network keeps along each axis. An int repeats for all
    # ``n_dim`` axes. A list gives one count per axis.
    n_modes: int | list[int] = 32
    # The width of the hidden layers of the network, in channels.
    hidden_channels: int = 64
    n_layers: int = Field(default=4, ge=1)
    """
    The number of Fourier layers.

    The default is the default of neuralop.
    """
    # How ``use_periodic_bc`` pads the input: ``circular`` or ``reflect``. ``None``
    # means ``reflect``.
    bc_mode: str | None = None
    # Whether the solver pads the input with ``bc_mode`` before the network and crops
    # the output after it.
    use_periodic_bc: bool = False


class ConvolutionalSurrogateModelConfig(NetworkSurrogateModelConfig):
    """
    The settings that the convolutional architectures share.

    A convolutional network convolves two spatial axes, so the config refuses any other
    ``n_dim``. It can wrap the domain: a periodic case sets ``use_periodic_bc``, and every
    convolution then reads the cells on the far side of the domain.
    """

    # Whether every convolution wraps around the domain. A case with a wall or an open
    # boundary sets it to false, and the convolutions then pad with zeros.
    use_periodic_bc: bool = True

    @model_validator(mode="after")
    def _the_network_convolves_two_axes(self) -> Self:
        if self.n_dim != CONV_SPATIAL_AXES:
            raise ValueError(
                f"{self.type} convolves {CONV_SPATIAL_AXES} spatial axes, "
                f"got n_dim {self.n_dim}"
            )
        return self


@SURROGATE_MODEL_CONFIGS.register
class BlockCNNSurrogateModelConfig(ConvolutionalSurrogateModelConfig):
    """The periodic CNN block-step surrogate: ``F`` or dist channels in, dists out."""

    # The tag that selects this architecture in ``SURROGATE_MODEL_CONFIGS``.
    type: Literal["block_cnn"] = "block_cnn"
    # A block moves the state by several solver steps.
    block_size: int = Field(default=4, ge=1)
    # The width of the hidden convolutions, in channels.
    hidden_channels: int = 64
    # The number of hidden convolutions, each followed by a GELU.
    n_layers: int = 6
    # The side of the hidden convolution kernels, in cells. It must be odd, so that the
    # convolutions keep the grid size.
    kernel_size: int = Field(default=3, ge=1)

    @model_validator(mode="after")
    def _the_kernel_keeps_the_grid(self) -> Self:
        if self.kernel_size % 2 == 0:
            raise ValueError(
                f"kernel_size {self.kernel_size} is even and shrinks the grid: "
                "give an odd size"
            )
        return self


@SURROGATE_MODEL_CONFIGS.register
class UNetSurrogateModelConfig(ConvolutionalSurrogateModelConfig):
    """
    The U-Net architecture for ``solver.type: surrogate``.

    The network is a U-Net [@Ronneberger2015]: a path that halves the grid, a path that
    doubles it, and a skip connection at each resolution. Its blocks are residual blocks of
    two 3x3 convolutions, and the grid is halved by a strided convolution and doubled by
    nearest-neighbour upsampling and a convolution, as in the modern U-Nets for PDEs
    [@Gupta2022, Sec. 3]. The normalisation is a group normalisation and the activation a
    GELU. The grid size must divide by ``2 ** n_levels``. The solver pads the input up to
    the next multiple and crops the output.
    """

    # The tag that selects this architecture in ``SURROGATE_MODEL_CONFIGS``.
    type: Literal["unet"] = "unet"
    # The width at the finest resolution, in channels. Each level down doubles it. A
    # multiple of ``norm_groups`` keeps the groups equal.
    hidden_channels: int = Field(default=32, ge=1)
    # The number of times that the network halves the grid.
    n_levels: int = Field(default=3, ge=1)
    # The residual blocks at each resolution, on the way down and on the way up.
    n_res_blocks: int = Field(default=2, ge=1)
    # The groups of the normalisation. The network uses the largest divisor of the width
    # that does not exceed it. ``0`` removes the normalisation.
    norm_groups: int = Field(default=8, ge=0)
    # A convolutional network keeps the step small, as the block CNN does.
    output: Literal["direct", "residual", "tendency"] = "residual"


@SURROGATE_MODEL_CONFIGS.register
class CNOSurrogateModelConfig(ConvolutionalSurrogateModelConfig):
    """
    The convolutional neural operator for ``solver.type: surrogate``.

    The network is the Operator U-Net of the convolutional neural operator
    [@Raonic2023, Sec. 2]. It treats the grid as the sampling of a band-limited function.
    Each activation upsamples its input by 2, applies the leaky ReLU and downsamples again
    [@Raonic2023, Eq. 2.6], so that the activation does not make features above the band
    of the grid. The paper resamples with a sinc filter [@Raonic2023, Eq. 2.5]. This
    network uses the anti-aliased bicubic filter of PyTorch in its place, which is
    close to a low-pass filter and not equal to it. The grid size must divide by
    ``2 ** n_levels``. The solver pads the input up to the next multiple and crops the
    output.
    """

    # The tag that selects this architecture in ``SURROGATE_MODEL_CONFIGS``.
    type: Literal["cno"] = "cno"
    # The width of the first level below the lift, in channels. Level ``i`` has
    # ``2 ** i * channel_multiplier`` channels, and the lift has half of the multiplier.
    channel_multiplier: int = Field(default=16, ge=2)
    # The number of times that the network halves the grid.
    n_levels: int = Field(default=4, ge=1)
    # The residual blocks at each level before the neck.
    n_res: int = Field(default=4, ge=1)
    # The residual blocks of the neck, at the coarsest level.
    n_res_neck: int = Field(default=4, ge=1)
    # Whether each convolution is followed by batch normalisation. The code that the
    # authors of the network release does it. The statistics of a batch change between
    # training and evaluation, which matters in a rollout of many steps, so a run can
    # turn it off.
    use_bn: bool = True
    # A convolutional network keeps the step small, as the block CNN does.
    output: Literal["direct", "residual", "tendency"] = "residual"


class TransformerSurrogateModelConfig(ConvolutionalSurrogateModelConfig):
    """
    The settings that the two transformer surrogates share.

    They are the hidden stream and its scale. The network reads the observables ``(density, velocity)`` of one frame and returns those of
    the frame one step later, on a grid that wraps around the domain. It lifts the observables
    to equilibrium populations with ``physics_scale``, so the config refuses a window and
    populations. The hidden stream is a stack of blocks: a periodic ``3 x 3`` convolution,
    global attention and an MLP.
    """

    # The network wraps around the domain by construction.
    use_periodic_bc: Literal[True] = True
    # The width of the hidden stream, in channels. A multiple of ``n_heads``.
    d_model: int = Field(default=128, ge=1)
    # The attention heads of each block.
    n_heads: int = Field(default=4, ge=1)
    # The blocks of the hidden stream. The kinetic transformer applies one transport and
    # one collision after each.
    n_layers: int = Field(default=4, ge=1)
    # The harmonics of the periodic position features, along each axis.
    n_position_harmonics: int = Field(default=16, ge=0)

    @model_validator(mode="after")
    def _the_stream_reads_the_observables_of_one_frame(self) -> Self:
        if self.d_model % self.n_heads:
            raise ValueError(
                f"d_model {self.d_model} does not divide into {self.n_heads} heads"
            )
        if self.dists:
            raise ValueError(
                f"{self.type} reads the observables and not populations: "
                f"dists must be empty, got {self.dists}"
            )
        if self.history != 1 or self.extrapolation_order:
            raise ValueError(
                f"{self.type} reads one frame: history must be 1 and "
                "extrapolation_order 0"
            )
        if self.time_conditioning != "none":
            raise ValueError(f"{self.type} does not read the time of its step")
        if self.physics_scale is None:
            raise ValueError(
                f"{self.type} scales the observables by the reference velocity: "
                "state physics_scale (Ma * c_s of the case)"
            )
        return self


@SURROGATE_MODEL_CONFIGS.register
class VanillaTransformerSurrogateModelConfig(TransformerSurrogateModelConfig):
    """
    The unconstrained transformer for ``solver.type: surrogate``.

    The hidden stream of the kinetic transformer with a residual head. It conserves
    nothing, and it is the control that isolates what the conservation costs. Its
    formulation is the one of every network surrogate: the ``representation`` scales the
    observables in and the answer out, and ``output`` sets the base of the prediction. The
    defaults are the physics scale on both sides and the residual form.
    """

    # The tag that selects this architecture in ``SURROGATE_MODEL_CONFIGS``.
    type: Literal["transformer"] = "transformer"
    # The physics scale on both sides, as the network of the kinetic transformer has it.
    representation: Representation = Field(
        default_factory=lambda: Representation(
            input=InputMap(kind="physics"), output=OutputScale(kind="physics")
        )
    )

    @field_validator("representation", mode="before")
    @classmethod
    def _a_part_that_the_block_leaves_out_keeps_the_physics_scale(
        cls, value: object
    ) -> object:
        """
        Fill the part of a partial ``representation`` block from the defaults.

        ``representation.output.kind=none`` alone leaves the input at the physics scale
        and does not reset it to the raw map of every other network.

        Args:
            value: The block as the config states it.

        Returns:
            The block with each part that it leaves out, and each key of a part that it
            states in part, at the physics scale.
        """
        if not isinstance(value, dict):
            return value
        default = {
            "input": InputMap(kind="physics").model_dump(),
            "output": OutputScale(kind="physics").model_dump(),
        }
        return {
            part: {**default[part], **(value.get(part) or {})} for part in default
        } | {key: v for key, v in value.items() if key not in default}


@SURROGATE_MODEL_CONFIGS.register
class KineticTransformerSurrogateModelConfig(TransformerSurrogateModelConfig):
    """
    The conservative kinetic transformer for ``solver.type: surrogate``.

    The observables are lifted to populations and pass through ``n_layers`` pairs of a transport
    and a collision. The transport moves each population between the cells of a window as a
    flux, so the sum of every population over the grid is exact. The collision changes the
    populations of one cell inside the kernel of the moment map, so the mass and the
    momentum of the cell are exact. The mass and the momentum of the grid are therefore
    conserved by construction. The lift is the second-order polynomial equilibrium of an
    isothermal lattice, so the lattice is unshifted.

    The network returns the next state, and its transports fix the units of what it
    scales. The config therefore keeps the ``direct`` form and the default representation.
    """

    # The tag that selects this architecture in ``SURROGATE_MODEL_CONFIGS``.
    type: Literal["kinetic_transformer"] = "kinetic_transformer"
    # The network returns the next state, so the formulation around it adds nothing.
    output: Literal["direct"] = "direct"
    # The network scales its own input and output from ``physics_scale``, so the
    # channels reach it as stored and its output is read back as it is.
    representation: Representation = Field(default_factory=Representation)
    # The radius of the transport window, in cells. The window is ``2r + 1`` cells on a
    # side and must fit in the grid.
    window_radius: int = Field(default=5, ge=1)
    # The width of the queries and the keys that set the transport weights.
    key_dim: int = Field(default=32, ge=1)

    @model_validator(mode="after")
    def _the_network_scales_its_own_input_and_output(self) -> Self:
        if self.representation != Representation():
            raise ValueError(
                f"{self.type} scales its own input and output: "
                "leave representation at its default"
            )
        return self


SurrogateModelConfig = Annotated[
    SerializeAsAny[SurrogateModelConfigBase],
    BeforeValidator(SURROGATE_MODEL_CONFIGS.validate),
]
"""The ``solver.model`` block: the architecture that its ``type`` selects among
:data:`SURROGATE_MODEL_CONFIGS`, which the built-in ones fill and a plugin adds to."""
