# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the stabilizer configs and the blocks StabilizerConfig, NumericStabilizerConfig.

The analytic configs are piecewise, entropy limiter, entropic and KBC. The learned
configs are MLP, Swin, UNet, CNN, DEQ and ViT. Each registers with
``STABILIZER_CONFIGS``, so a plugin adds its own. ``NUMERIC_STABILIZER_CONFIGS`` is the
subset that a collision takes, the models that extend :class:`NumericStabilizer`. This
file is separate because ``neurde.config.common.collision``, ModelConfig and the learned
collisions in :mod:`neurde.solver.lbm.collisions` import it.
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    SerializeAsAny,
    model_validator,
)

from ..common.normalization import FrontEndConfig
from ..variants import Variants
from .calculators import AnyCalculatorConfig, DistRef


class FilterConfig(BaseModel):
    """
    The filter that restricts the cells where a stabilizer acts.

    The model acts where the calculator ``function`` evaluates to at least ``cutoff``.
    The calculator must emit a single field.
    """

    model_config = ConfigDict(extra="forbid")

    # The calculator that scores each cell. It emits one field, which ``cutoff`` bounds.
    function: AnyCalculatorConfig
    # The score at or above which the model acts. It has the unit of the output of
    # ``function``.
    cutoff: float

    @model_validator(mode="after")
    def _function_needs_no_grid(self) -> FilterConfig:
        """
        Refuse a calculator that differentiates over a grid.

        The filter runs inside the stabilizer, which has no grid. A curl, a
        divergence or a gradient raises at the first step, so the config refuses it.

        Returns:
            The config itself.

        Raises:
            ValueError: If the calculator takes a spatial derivative.
        """
        if self.function.differentiates:
            raise ValueError(
                f"the filter calculator {self.function.type!r} takes a spatial "
                "derivative, and a stabilizer has no grid to take it over: use a "
                "calculator of the populations or the observables, such as `neq`, "
                "`hellinger` or `mach`"
            )
        return self


class StabilizerConfigBase(BaseModel):
    """The field that every stabilizer config has: the tag that names it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: str
    """Which model: the tag of the class that reads the block."""


STABILIZER_CONFIGS = Variants("stabilizer", StabilizerConfigBase)
"""The models of a stabilizer block by ``type``: a model registers its own."""


class NumericStabilizer:
    """
    Marks a stabilizer config that is a numeric rule for the scale of a collision.

    A collision states one of these as its ``stabilizer``, and a learned model is the
    task's. A config joins ``NUMERIC_STABILIZER_CONFIGS`` by extending the marker.
    """


NUMERIC_STABILIZER_CONFIGS = STABILIZER_CONFIGS.subset(
    "numeric stabilizer", NumericStabilizer
)
"""The models that a collision states as its ``stabilizer``: the numeric ones."""


@STABILIZER_CONFIGS.register
class PiecewiseStabilizerConfig(StabilizerConfigBase, NumericStabilizer):
    """The piecewise linear stability scaling, set by tolerance thresholds."""

    # The tag that selects this class in ``STABILIZER_CONFIGS``.
    type: Literal["piecewise"] = "piecewise"
    # The populations the model reads, each with its equilibrium, such as ``F`` and
    # ``Feq``. A config without it is a validation error.
    input_dists: list[str]
    # The upper edges of the bands of ``stability_eps``, the relative departure from
    # equilibrium (dimensionless). They rise strictly.
    tolerances: list[float]
    # The stability scale of each band, one per tolerance. A cell below
    # ``tolerances[i]`` and not below the previous one takes ``scales[i]``. A cell at or
    # above the last tolerance takes ``2 tau``.
    scales: list[float]


@STABILIZER_CONFIGS.register
class EntropyLimiterStabilizerConfig(StabilizerConfigBase, NumericStabilizer):
    """The nonequilibrium-entropy limiter ([@Brownlee2008])."""

    # The tag that selects this class in ``STABILIZER_CONFIGS``.
    type: Literal["entropy_limiter"] = "entropy_limiter"
    # trim: a cell above `threshold` is equilibrated (Ehrenfests' steps).
    # homothety: its departure from equilibrium is scaled back to the threshold's.
    # median: its departure is scaled to the median of its neighbours', when that is smaller.
    # smooth: its departure is scaled by 1 / (1 + steepness * dS ** exponent) in every cell.
    mode: Literal["trim", "homothety", "median", "smooth"]
    # The nonequilibrium entropy `delta` above which a cell is limited (every mode
    # but smooth).
    threshold: float = Field(default=1e-3, gt=0.0)
    # The coefficient of ``dS ** exponent`` in the factor ``1 / (1 + steepness * dS **
    # exponent)``. Only the ``smooth`` mode reads it.
    steepness: float = Field(default=1.0, gt=0.0)
    # The power of ``dS`` in that factor, as above. Only the ``smooth`` mode reads it.
    exponent: float = Field(default=1.0, gt=0.0)
    # The populations the model reads, each with its equilibrium, such as ``F`` and
    # ``Feq``. The model needs at least one population with its equilibrium.
    input_dists: list[str]


@STABILIZER_CONFIGS.register
class EntropicStabilizerConfig(StabilizerConfigBase, NumericStabilizer):
    """The entropic stability criterion, with no learned parameters."""

    # The tag that selects this class in ``STABILIZER_CONFIGS``.
    type: Literal["entropic"] = "entropic"
    # uint8 cell maps when store_cell_maps / record_cell_maps: keep <= 255.
    max_iterations: int = 20
    # Tolerance on the Newton step in alpha. It is sqrt(machine eps) when unset.
    tol: float | None = None
    # A population and its equilibrium, such as ``F`` and ``Feq``, in either order. The
    # model needs exactly these two.
    input_dists: list[str]


@STABILIZER_CONFIGS.register
class KBCStabilizerConfig(StabilizerConfigBase, NumericStabilizer):
    """
    The stabilizer ``gamma`` of the KBC collision.

    ``gamma`` is a rate in units of ``beta``. The collision relaxes with it the part of
    a departure outside the conserved moments and the shear stress. ``gamma = 2`` is
    BGK. ``1 / beta`` drops that part.
    """

    # The tag that selects this class in ``STABILIZER_CONFIGS``.
    type: Literal["kbc"] = "kbc"
    rule: Literal["entropic", "regularized"] = "entropic"
    """
    The rule that sets ``gamma``.

    ``"entropic"`` takes it from the entropy, per cell and step ([@Bosch2015, Eq. 39]). ``"regularized"`` fixes it at ``1 / beta``, the control
    of the paper.
    """
    bound: Literal["contraction"] | None = None
    """
    A bound on ``gamma`` for the entropic rule.

    ``"contraction"`` keeps ``0 <= beta gamma <= 2``. These are the rates at which the
    higher-order part is not amplified (``|1 - beta gamma| <= 1``). When unset,
    ``gamma`` stays as the paper has it.
    """

    @model_validator(mode="after")
    def _a_bound_is_for_the_entropic_rule(self) -> KBCStabilizerConfig:
        if self.rule == "regularized" and self.bound is not None:
            raise ValueError(
                "stabilizer.bound bounds the entropic stabilizer; the regularized one is "
                "fixed at 1 / beta, which is inside any bound."
            )
        return self


class LearnedStabilizerConfig(BaseModel):
    """
    The fields that every learned stabilizer shares.

    They are its inputs, the front end of its features and the interval of its scale.
    Most models output a point ``y`` of an unbounded chart of the departure of the scale
    from ``alpha_init`` (``neurde.solver.lbm.collisions.common.chart``). The chart
    saturates at ``alpha_min`` and ``alpha_max``. Its slope at the origin is fitted to
    the scale of the teacher, as the centres and scales of the front end are. The
    ``deq`` and ``paper_entropy_root_deq`` models build the chart but do not use it.
    They start at ``alpha_init`` and clamp each iterate to the interval. The common base
    class builds the chart for every learned model, and its buffers are keys of the
    checkpoints, so removing it from these two would break their saved checkpoints.
    """

    model_config = ConfigDict(extra="forbid")

    INTERFACE_EXEMPT: ClassVar[frozenset[str]] = frozenset(
        {"front_end.fit_batches", "front_end.cells_per_batch"}
    )
    """
    The settings that a checkpoint can load under a different value of.

    How the front end was fitted does not change the function of the parameters the model
    holds (``neurde.checkpoints.interface``).
    """

    reads_equilibrium: ClassVar[bool] = False
    """
    Whether the model solves the entropy balance of its first population.

    Such a model reads the equilibrium of that population (``Feq`` of ``F``) from each
    batch, whether or not the equilibrium is one of its features.
    """

    # The populations that form the features, as stored labels or calculators, in
    # channel order. ``None`` adds none. The DEQ types read the first one and its
    # equilibrium.
    input_dists: list[DistRef] | None = None
    # The observables that form the features, after the populations. ``"all"`` takes
    # every observable except the time keys. A name that is no observable falls back to
    # the scalar of that name in ``physics.parameters``. ``None`` adds none.
    input_observables: list[DistRef] | str | None = None
    # The transform of the features before the network, with the size of its fit on the
    # train split. The fit of the chart takes its ``cells_per_batch`` too.
    front_end: FrontEndConfig = Field(default_factory=FrontEndConfig)
    # The lower end of the interval of the scale ``alpha``, which is dimensionless. It
    # lies below ``alpha_init``.
    alpha_min: float = 1.0
    # The scale where the model output is zero. The DEQ types start their solve there,
    # and the ``mlp`` type with a filter keeps it in the cells outside the filter. A
    # value of 2 is plain BGK. It lies strictly inside the interval.
    alpha_init: float = 2.0
    # The upper end of the interval of the scale. It lies above ``alpha_init``.
    alpha_max: float = 3.0

    @model_validator(mode="after")
    def _interval_surrounds_the_centre(self) -> LearnedStabilizerConfig:
        if not self.alpha_min < self.alpha_init < self.alpha_max:
            raise ValueError(
                "alpha_init must lie strictly inside [alpha_min, alpha_max], "
                f"got {self.alpha_min}, {self.alpha_init}, {self.alpha_max}"
            )
        return self


@STABILIZER_CONFIGS.register
class MLPStabilizerConfig(LearnedStabilizerConfig, StabilizerConfigBase):
    """The MLP-based adaptive stabilizer scaling."""

    # Where the network runs does not change the function of the parameters it holds.
    INTERFACE_EXEMPT: ClassVar[frozenset[str]] = (
        LearnedStabilizerConfig.INTERFACE_EXEMPT | {"filter_config"}
    )

    # The tag that selects this class in ``STABILIZER_CONFIGS``.
    type: Literal["mlp"] = "mlp"
    # The widths of the dense layers, input first and output last. A ``-1`` stands for
    # the number of feature channels.
    layer_widths: list[int]
    # The activation between layers: ``tanh``, ``relu``, ``gelu`` or ``selu``, in any
    # case.
    activation: str = "relu"
    # The activation after the last layer, from the same names. ``None`` adds none.
    output_activation: str | None = None
    # The cells where the network runs. The other cells keep ``alpha_init``. ``None``
    # means every cell.
    filter_config: FilterConfig | None = None


@STABILIZER_CONFIGS.register
class SwinStabilizerConfig(LearnedStabilizerConfig, StabilizerConfigBase):
    """The Swin Transformer-based stabilizer scaling."""

    # The tag that selects this class in ``STABILIZER_CONFIGS``.
    type: Literal["swin"] = "swin"
    # The channels of the network input. ``None`` or ``-1`` takes the number of feature
    # channels.
    in_channels: int | None = None
    # The channels of the stem and of every block. It is divisible by ``num_heads``.
    embed_dim: int
    # The number of Swin blocks, at least 1. The blocks alternate window and
    # shifted-window attention.
    depth: int
    # The number of attention heads of each block. It divides ``embed_dim``.
    num_heads: int
    # The side of an attention window, in cells, at least 2. The shifted blocks move the
    # windows by half of it, rounded down.
    window_size: int
    # The hidden width of the MLP of each block, as a multiple of ``embed_dim``.
    mlp_ratio: float
    # The dropout probability in the attention weights, the projection and the MLP of
    # each block.
    dropout: float


@STABILIZER_CONFIGS.register
class UNetStabilizerConfig(LearnedStabilizerConfig, StabilizerConfigBase):
    """The U-Net-based stabilizer scaling."""

    # The tag that selects this class in ``STABILIZER_CONFIGS``.
    type: Literal["unet"] = "unet"
    # The channels of the network input. ``None`` or ``-1`` takes the number of feature
    # channels.
    in_channels: int | None = None
    # The channels of each encoder level, from the finest to the coarsest. The
    # bottleneck has twice the last entry. The decoder mirrors the list.
    features: list[int]
    # Whether a batch norm follows each convolution. ``None`` means true.
    use_batch_norm: bool | None = None


@STABILIZER_CONFIGS.register
class CNNStabilizerConfig(LearnedStabilizerConfig, StabilizerConfigBase):
    """The CNN-based stabilizer scaling."""

    # The tag that selects this class in ``STABILIZER_CONFIGS``.
    type: Literal["cnn"] = "cnn"
    # The channel counts of the convolution stack, input first and output last. A ``-1``
    # stands for the number of feature channels.
    conv_filters: list[int]
    # The kernel size of the convolutions: one size for every layer, or one size for
    # each layer.
    conv_kernels: int | list[int]
    # The widths of the dense head on the convolution output, input first. The first
    # width equals the last entry of ``conv_filters``.
    mlp_widths: list[int]
    # The activation between convolutions: ``tanh``, ``relu``, ``gelu`` or ``selu``, in
    # any case.
    conv_activation: str = "relu"
    # The activation between the layers of the head, from the same names.
    mlp_activation: str = "relu"
    # The activation after the last layer of the head. ``None`` adds none.
    mlp_output_activation: str | None = None


@STABILIZER_CONFIGS.register
class BGKStabilizerConfig(StabilizerConfigBase):
    """
    The scale of plain BGK, ``alpha = 2`` in every cell.

    ``dist_label`` names the population whose shape the scale takes.
    """

    # The tag that selects this class in ``STABILIZER_CONFIGS``.
    type: Literal["bgk"] = "bgk"
    # The population whose grid the scale takes: the scale is 2 in every cell of it,
    # with one channel.
    dist_label: str = "F"


@STABILIZER_CONFIGS.register
class DEQStabilizerConfig(LearnedStabilizerConfig, StabilizerConfigBase):
    """The learned stabilizer that finds ``alpha`` as a DEQ fixed point."""

    # The fixed-point solve: the same fixed point at any of these.
    INTERFACE_EXEMPT: ClassVar[frozenset[str]] = (
        LearnedStabilizerConfig.INTERFACE_EXEMPT
        | {
            "step_size",
            "deq_max_iterations",
            "deq_tol",
            "f_solver",
            "b_solver",
        }
    )

    reads_equilibrium = True

    # The tag that selects this class in ``STABILIZER_CONFIGS``.
    type: Literal["deq"] = "deq"
    # The widths of the pointwise convolutions of the update network, input first and
    # output last. A ``-1`` stands for the feature channels plus 3, the channels of
    # ``alpha - 2`` and the two hints.
    layer_widths: list[int]
    # The activation between layers. The last layer always uses ``tanh``.
    activation: Literal["relu", "gelu", "silu", "tanh"] = "relu"
    # The weight of the network prediction in the blend ``(1 - step_size) alpha +
    # step_size prediction``. It lies in ``(0, 1]``.
    step_size: float = 0.1
    # The most iterations of each solve, forward and backward. ``None`` means 30. The
    # two entropy-root types default to 18. The defaults differ and the presets set the
    # value.
    deq_max_iterations: int | None = None
    # The stopping tolerance of the torchdeq solves, on the absolute residual norm of
    # each sample. ``None`` means 1e-3.
    deq_tol: float | None = None
    # The torchdeq forward solver: ``anderson``, ``broyden``, ``fixed_point_iter`` or
    # ``simple_fixed_point_iter``. ``None`` means ``anderson``.
    f_solver: str | None = None
    # The torchdeq backward solver, from the same names. ``None`` means ``anderson``.
    b_solver: str | None = None


@STABILIZER_CONFIGS.register
class EntropyRootDEQStabilizerConfig(LearnedStabilizerConfig, StabilizerConfigBase):
    """
    The learned surrogate for the ELBM entropy root ``alpha⋆``.

    The model finds the fixed point with torchdeq.
    """

    # The fixed-point solve and its gradient: the same fixed point at any of these.
    INTERFACE_EXEMPT: ClassVar[frozenset[str]] = (
        LearnedStabilizerConfig.INTERFACE_EXEMPT
        | {
            "deq_max_iterations",
            "deq_tol",
            "f_solver",
            "b_solver",
            "deq_damping",
            "ift",
            "use_fixed_iter",
        }
    )

    reads_equilibrium = True

    # The tag that selects this class in ``STABILIZER_CONFIGS``.
    type: Literal["entropy_root_deq"] = "entropy_root_deq"
    # The most iterations of each solve, forward and backward. ``None`` means 18. The
    # ``deq`` type defaults to 30. The defaults differ and the presets set the value.
    deq_max_iterations: int | None = None
    # The stopping tolerance of the torchdeq solves, on the absolute residual norm of
    # each sample. ``None`` means 1e-3.
    deq_tol: float | None = None
    # The torchdeq forward solver: ``anderson``, ``broyden``, ``fixed_point_iter`` or
    # ``simple_fixed_point_iter``. ``None`` means ``broyden``.
    f_solver: str | None = None
    # The torchdeq backward solver, from the same names. ``None`` means ``broyden``.
    b_solver: str | None = None
    # Whether torchdeq differentiates the solution with the implicit function theorem.
    # ``None`` means true.
    ift: bool | None = None
    # Whether both solvers are ``fixed_point_iter``, which ignores ``f_solver`` and
    # ``b_solver``. ``None`` means false.
    use_fixed_iter: bool | None = None
    # The channels of the encoder output and of the hidden layers of the update network.
    # ``None`` means 64.
    hidden_dim: int | None = None
    # The number of layers of the update network, readout included. A value below 3
    # gives 3. ``None`` means 5.
    num_layers: int | None = None
    # The kernel size of the two encoder convolutions. It is odd and positive. ``None``
    # means 3.
    encoder_kernel: int | None = None
    # The kernel size of the update network, except its 1x1 readout. It is odd and
    # positive. ``None`` means 3.
    update_kernel: int | None = None
    # The activation after each convolution of the encoder and of the update network.
    activation: Literal["relu", "gelu", "silu", "tanh"] = "relu"
    # The gain in the residual hint ``sign(G) log(1 + gain |G|)``, with ``G`` the
    # entropy residual. ``None`` means 1e10.
    residual_hint_gain: float | None = None
    # The gain on the Newton step, clamped to ``[-1, 1]``, before its ``tanh``. Only the
    # ``newton`` hint reads it. ``None`` means 1e3.
    newton_hint_gain: float | None = None
    # The gain in the signed logarithm of ``dH/dalpha``. Only the ``derivative`` hint
    # reads it. ``None`` means 1e5.
    derivative_hint_gain: float | None = None
    # The direction hint. ``newton`` gives the Newton step through ``tanh``.
    # ``derivative`` gives ``dH/dalpha`` through a signed logarithm. ``None`` means
    # ``newton``.
    physics_hint: Literal["newton", "derivative"] | None = None
    # The damping of the latent update, in ``(0, 1]``. It does not change the fixed
    # point. ``None`` means 0.1.
    deq_damping: float | None = None


@STABILIZER_CONFIGS.register
class PaperEntropyRootDEQStabilizerConfig(
    LearnedStabilizerConfig, StabilizerConfigBase
):
    """
    The entropy-root DEQ as the entropic learned closure paper describes it.

    The code is in
    :mod:`neurde.solver.lbm.collisions.entropic.learned.paper_entropy_root_deq`.
    ``alpha`` is the DEQ state. The convolution stacks use ``GroupNorm`` ([@LaraBenitez2026, App. C]).
    The residual hint has gain ``1e10``. The Newton hint passes through ``tanh`` at gain
    ``1e3`` ([@LaraBenitez2026, Table 4]). The defaults are the paper's.
    """

    # The fixed-point solve and its gradient: the same fixed point at any of these.
    INTERFACE_EXEMPT: ClassVar[frozenset[str]] = (
        LearnedStabilizerConfig.INTERFACE_EXEMPT
        | {"deq_max_iterations", "deq_tol", "f_solver", "b_solver", "ift"}
    )

    reads_equilibrium = True

    # The tag that selects this class in ``STABILIZER_CONFIGS``.
    type: Literal["paper_entropy_root_deq"] = "paper_entropy_root_deq"
    # The most iterations of each solve, forward and backward. The default is 18, as in
    # ``entropy_root_deq``. The ``deq`` type defaults to 30. The presets set the value.
    deq_max_iterations: int = Field(default=18, ge=1)
    # The stopping tolerance of the torchdeq solves, on the absolute residual norm of
    # each sample.
    deq_tol: float = Field(default=1e-3, gt=0.0)
    # The torchdeq forward solver: ``anderson``, ``broyden``, ``fixed_point_iter`` or
    # ``simple_fixed_point_iter``.
    f_solver: str = "broyden"
    # The torchdeq backward solver, from the same names.
    b_solver: str = "broyden"
    # Whether torchdeq differentiates the solution with the implicit function theorem.
    ift: bool = True
    hidden_dim: int = Field(default=64, ge=8, multiple_of=8)
    """
    The hidden dimension, a multiple of 8.

    The groups of the norms are ``min(4, hidden_dim // 4)``, and half that on the last,
    half-width layer.
    """
    # The number of layers of the update network, readout included.
    num_layers: int = Field(default=5, ge=3)
    # The activation after each convolution of the encoder and of the update network.
    activation: Literal["relu", "gelu", "silu", "tanh"] = "relu"
    residual_hint_gain: float = Field(default=1e10, gt=0.0)
    """The residual hint is ``sign(G) log(1 + gain |G|)``."""
    newton_hint_gain: float = Field(default=1e3, gt=0.0)
    """The Newton hint is ``tanh(gain * step)`` of the step clipped to ``[-1, 1]``."""


class DEQSolverConfig(BaseModel):
    """The fixed-point solve of a native DEQ stabilizer, with its gradient."""

    model_config = ConfigDict(extra="forbid")

    # The most iterations of the forward solve. The adjoint solve has
    # ``adjoint_max_iterations``.
    max_iterations: int = Field(default=18, ge=1)
    tol: float = Field(default=1e-2, ge=0.0)
    """
    The tolerance on the relative per-cell RMS residual of each sample.

    The residual is ``rms(g(y) − y) / rms(y)``. A value of 0 runs ``max_iterations``
    iterations.
    """
    damping: float = Field(default=0.1, gt=0.0, le=1.0)
    """
    The damping ``λ`` of the iterated map ``(1 − λ) y + λ g(y)``.

    The map has the same fixed point. The damping conditions it for longer-horizon
    training.
    """
    check_every: int = Field(default=1, ge=1)
    """
    The number of iterations between the host's looks at which samples have converged.

    Each look waits for the device and drops the converged samples from the work. One
    iteration was faster than four. The saved evaluations cost more than the waits.
    """
    adjoint: Literal["broyden", "neumann", "jacobian_free"] = "broyden"
    """
    How the backward pass applies ``(I − Jᵀ)⁻¹``.

    ``broyden`` solves it with Broyden's method. ``neumann`` uses a truncated Neumann
    series. ``jacobian_free`` drops it, which means ``I`` and jacobian-free
    backpropagation.
    """
    # The most iterations of the Broyden solve of the adjoint. Only ``adjoint: broyden``
    # reads it.
    adjoint_max_iterations: int = Field(default=18, ge=1)
    # The relative per-cell RMS residual below which the adjoint solve stops, as for
    # ``tol``. A value of 0 runs ``adjoint_max_iterations`` iterations. Only ``adjoint:
    # broyden`` reads it.
    adjoint_tol: float = Field(default=1e-2, ge=0.0)
    # The number of terms of the truncated Neumann series, the first being ``I``. Only
    # ``adjoint: neumann`` reads it.
    neumann_terms: int = Field(default=4, ge=1)


@STABILIZER_CONFIGS.register
class NativeDEQStabilizerConfig(LearnedStabilizerConfig, StabilizerConfigBase):
    """The entropy-root DEQ on the native solver (``DEQSolverConfig``)."""

    # The solve and its gradient (``solver``) and the entropy's implementation do not
    # change the function of the parameters.
    INTERFACE_EXEMPT: ClassVar[frozenset[str]] = (
        LearnedStabilizerConfig.INTERFACE_EXEMPT | {"solver"}
    )

    reads_equilibrium = True

    # The tag that selects this class in ``STABILIZER_CONFIGS``.
    type: Literal["native_deq"] = "native_deq"
    # The fixed-point solve and its implicit gradient.
    solver: DEQSolverConfig = Field(default_factory=DEQSolverConfig)
    # The channels of the encoder output and of the hidden layers of the update network.
    hidden_dim: int = 64
    # The number of layers of the update network, readout included. A value below 3
    # gives 3.
    num_layers: int = 5
    # The kernel size of the two encoder convolutions. It is odd and positive.
    encoder_kernel: int = 3
    # The kernel size of the update network, except its 1x1 readout. It is odd and
    # positive.
    update_kernel: int = 3
    # The activation after each convolution of the encoder and of the update network.
    activation: Literal["relu", "gelu", "silu", "tanh"] = "relu"
    # The gain in the residual hint ``sign(G) log(1 + gain |G|)``, with ``G`` the
    # entropy residual.
    residual_hint_gain: float = 1e10
    # The gain on the Newton step, clamped to ``[-1, 1]``, before its ``tanh``. Only the
    # ``newton`` hint reads it.
    newton_hint_gain: float = 1e3
    # The gain in the signed logarithm of ``dH/dalpha``. Only the ``derivative`` hint
    # reads it.
    derivative_hint_gain: float = 1e5
    # The direction hint. ``newton`` gives the Newton step through ``tanh``.
    # ``derivative`` gives ``dH/dalpha`` through a signed logarithm.
    physics_hint: Literal["newton", "derivative"] = "newton"


@STABILIZER_CONFIGS.register
class ViTStabilizerConfig(LearnedStabilizerConfig, StabilizerConfigBase):
    """The ViT-based stabilizer scaling."""

    # The tag that selects this class in ``STABILIZER_CONFIGS``.
    type: Literal["vit"] = "vit"
    # The channels of the network input. ``-1`` takes the number of feature channels.
    in_channels: int = -1
    # The side of a square patch, in cells. It divides both sizes of the grid.
    patch_size: int
    # The width of the embedding of a patch, which is also the width of the transformer.
    # It is divisible by ``num_heads``.
    embed_dim: int
    # The number of transformer encoder layers.
    depth: int
    # The number of attention heads of each layer.
    num_heads: int
    # The hidden width of the feed-forward network of each encoder layer.
    mlp_dim: int
    # The dropout probability in the encoder layers and after their final norm.
    dropout: float = 0.1


NumericStabilizerConfig = Annotated[
    SerializeAsAny[StabilizerConfigBase],
    BeforeValidator(NUMERIC_STABILIZER_CONFIGS.validate),
]
"""
The numeric rules for the scale that a collision relaxes with.

A case states one on its collision (``case.collision.stabilizer``). The rule is the
model that its ``type`` selects among :data:`NUMERIC_STABILIZER_CONFIGS`. A learned model is the
task's (``model=``), and the collision takes it as the rule it was trained on.
"""

StabilizerConfig = Annotated[
    SerializeAsAny[StabilizerConfigBase],
    BeforeValidator(STABILIZER_CONFIGS.validate),
]
"""
The stabilizer rules of any kind, numeric or learned.

The rule is the model that its ``type`` selects among :data:`STABILIZER_CONFIGS`, which
the built-in ones fill and a plugin adds to.
"""
