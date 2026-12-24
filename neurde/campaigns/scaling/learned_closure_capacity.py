# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Build the capacity points of the learned closure MLP campaigns: layers and rates.

A ``ScalePoint`` pairs the coefficient and basis architectures with a learning rate. The
module also builds the Hydra overrides of a point and rebuilds a point from a manifest
entry. It checks that a resume directory matches a point.

This is a separate file because ``families/learned_closure_mlp.py`` adapts it to the family
interface, ``campaign_schema.py`` imports its types and the DEQ family imports its
learning-rate rule. It keeps the learned closure ladder logic apart from the interface.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from neurde.campaigns.common.overrides import name_datasets_of_training, render_override

if TYPE_CHECKING:
    from neurde.campaigns.scaling.campaign_schema import CampaignSpec
    from neurde.campaigns.scaling.manifest import CampaignManifest, ManifestEntry

LrRule = Literal["inv_width", "inv_width_sq", "fixed"]
ScalingMode = Literal["symmetric", "coeff_only", "basis_only", "rank_only"]

COEFF_PREFIX = "model.equilibrium_closure.G.method.coeff_layers"
BASIS_PREFIX = "model.equilibrium_closure.G.method.basis_layers"


@dataclass(frozen=True)
class ScalePoint:
    """
    One architecture and learning rate of a learned closure width ladder.

    Args:
        coeff_width: The hidden width of the coefficient network.
        basis_width: The hidden width of the basis network.
        rank: The rank: the last layer size of both networks.
        coeff_layers: The layer sizes of the coefficient network.
        basis_layers: The layer sizes of the basis network.
        learning_rate: The learning rate of the point.
        label: The name of the point. An empty label gives the default label.
        scaling_mode: The mode that built the point. ``None`` when no campaign built it.
    """

    coeff_width: int
    basis_width: int
    rank: int
    coeff_layers: tuple[int, ...]
    basis_layers: tuple[int, ...]
    learning_rate: float
    label: str
    scaling_mode: ScalingMode | None = None

    @property
    def width(self) -> int:
        """The swept capacity: the rank, the basis width or the coefficient width."""
        if self.scaling_mode == "rank_only":
            return self.rank
        if self.scaling_mode == "basis_only":
            return self.basis_width
        return self.coeff_width

    @property
    def run_suffix(self) -> str:
        """The name of the run of the point: its label or the default label."""
        return self.label or default_scale_label(
            self.coeff_width, self.basis_width, self.rank
        )


def mlp_layer_stack(
    width: int,
    *,
    input_dim: int,
    half_width: int | None = None,
    rank: int | None = None,
) -> list[int]:
    """
    Build the layer sizes ``[input, half, width, width, width, rank]`` of an MLP.

    The layout matches the cylinder learned closure G MLP.

    Args:
        width: The hidden width: an even integer of at least 8.
        input_dim: The input size.
        half_width: The size of the first hidden layer. ``None`` is half of ``width``.
        rank: The output size. ``None`` is ``half_width``.

    Returns:
        The six layer sizes.

    Raises:
        ValueError: If ``width`` is odd or below 8, or if the first hidden layer or the
            rank is below 1.
    """
    if width < 8 or width % 2 != 0:
        raise ValueError(f"width must be an even integer >= 8, got {width!r}")
    half = half_width if half_width is not None else width // 2
    if half < 1:
        raise ValueError(f"half_width must be positive, got {half!r}")
    p = rank if rank is not None else half
    if p < 1:
        raise ValueError(f"rank must be positive, got {p!r}")
    return [input_dim, half, width, width, width, p]


def asymmetric_scale_label(coeff_width: int, basis_width: int, rank: int) -> str:
    """
    Name a point by its coefficient width, basis width and rank.

    Args:
        coeff_width: The hidden width of the coefficient network.
        basis_width: The hidden width of the basis network.
        rank: The rank.

    Returns:
        The label ``cw<coeff_width>_bw<basis_width>_p<rank>``.
    """
    return f"cw{coeff_width}_bw{basis_width}_p{rank}"


def default_scale_label(
    coeff_width: int,
    basis_width: int,
    rank: int,
    *,
    scaling_mode: ScalingMode | None = None,
) -> str:
    """
    Name a point when the caller gives no label.

    The ``rank_only``, ``coeff_only`` and ``basis_only`` modes and a point with unequal
    widths use the explicit label. A point with equal widths is ``w<width>`` when its
    rank is half the width, and ``w<width>_p<rank>`` otherwise.

    Args:
        coeff_width: The hidden width of the coefficient network.
        basis_width: The hidden width of the basis network.
        rank: The rank.
        scaling_mode: The scaling mode of the campaign. ``None`` when no campaign builds
            the point.

    Returns:
        The label.
    """
    if scaling_mode == "rank_only":
        return f"cw{coeff_width}_bw{basis_width}_p{rank}"
    if scaling_mode in ("coeff_only", "basis_only"):
        return asymmetric_scale_label(coeff_width, basis_width, rank)
    if coeff_width == basis_width:
        if rank == coeff_width // 2:
            return f"w{coeff_width}"
        return f"w{coeff_width}_p{rank}"
    return asymmetric_scale_label(coeff_width, basis_width, rank)


def dense_net_param_count(layers: tuple[int, ...] | list[int]) -> int:
    """
    Count the parameters of a stack of linear layers, with a bias in each.

    Args:
        layers: The layer sizes, from input to output.

    Returns:
        The parameter count. A stack of fewer than two sizes has none.
    """
    layers = [int(x) for x in layers]
    if len(layers) < 2:
        return 0
    return sum(
        layers[i] * layers[i + 1] + layers[i + 1] for i in range(len(layers) - 1)
    )


def learned_closure_mlp_param_count(point: ScalePoint) -> int:
    """
    Count the parameters of the coefficient and basis networks of a point.

    Args:
        point: The point.

    Returns:
        The sum of the two counts.
    """
    return dense_net_param_count(point.coeff_layers) + dense_net_param_count(
        point.basis_layers
    )


def learning_rate_for_width(
    width: int,
    *,
    ref_width: int,
    ref_lr: float,
    rule: LrRule,
) -> float:
    """
    Scale the reference learning rate to a width.

    The ``fixed`` rule keeps the reference rate. The ``inv_width`` rule multiplies it by
    the reference width over the width. The ``inv_width_sq`` rule multiplies it by the
    square of that ratio.

    Args:
        width: The width of the point.
        ref_width: The reference width. Positive.
        ref_lr: The learning rate at the reference width. Positive.
        rule: The scaling rule.

    Returns:
        The learning rate of the point.

    Raises:
        ValueError: If ``ref_width`` or ``ref_lr`` is not positive, or the rule is
            unknown.
    """
    if ref_width <= 0 or ref_lr <= 0:
        raise ValueError("ref_width and ref_lr must be positive")
    if rule == "fixed":
        return ref_lr
    ratio = ref_width / width
    if rule == "inv_width":
        return ref_lr * ratio
    if rule == "inv_width_sq":
        return ref_lr * ratio * ratio
    raise ValueError(f"unknown lr rule: {rule!r}")


def scale_point_asymmetric(
    coeff_width: int,
    basis_width: int,
    *,
    rank: int | None = None,
    ref_lr_width: int = 128,
    ref_lr: float = 5e-4,
    rule: LrRule = "inv_width",
    lr_width: int | None = None,
    label: str | None = None,
    scaling_mode: ScalingMode | None = None,
    coeff_input_dim: int = 4,
    basis_input_dim: int = 2,
) -> ScalePoint:
    """
    Build a point with independent coefficient and basis widths and a shared rank.

    The stacks come from :func:`mlp_layer_stack`, which raises ``ValueError`` for a
    width that is odd or below 8.

    Args:
        coeff_width: The hidden width of the coefficient network.
        basis_width: The hidden width of the basis network.
        rank: The shared rank. ``None`` is half of ``coeff_width``.
        ref_lr_width: The width at which ``ref_lr`` applies.
        ref_lr: The learning rate at ``ref_lr_width``.
        rule: The learning-rate rule.
        lr_width: The width that drives the learning rate. ``None`` is ``coeff_width``.
        label: The name of the point. ``None`` gives the default label.
        scaling_mode: The scaling mode of the campaign.
        coeff_input_dim: The input size of the coefficient network.
        basis_input_dim: The input size of the basis network.

    Returns:
        The point.

    Raises:
        ValueError: If the two stacks end in different ranks.
    """
    p = rank if rank is not None else coeff_width // 2
    coeff_layers = tuple(
        mlp_layer_stack(coeff_width, input_dim=coeff_input_dim, rank=p)
    )
    basis_layers = tuple(
        mlp_layer_stack(basis_width, input_dim=basis_input_dim, rank=p)
    )
    if coeff_layers[-1] != basis_layers[-1]:
        raise ValueError(
            f"coeff and basis stacks must share rank (last layer); got "
            f"{coeff_layers[-1]} vs {basis_layers[-1]}"
        )
    lr_axis = lr_width if lr_width is not None else coeff_width
    lr = learning_rate_for_width(
        lr_axis, ref_width=ref_lr_width, ref_lr=ref_lr, rule=rule
    )
    resolved_label = label or default_scale_label(
        coeff_width, basis_width, p, scaling_mode=scaling_mode
    )
    return ScalePoint(
        coeff_width=coeff_width,
        basis_width=basis_width,
        rank=p,
        coeff_layers=coeff_layers,
        basis_layers=basis_layers,
        learning_rate=lr,
        label=resolved_label,
        scaling_mode=scaling_mode,
    )


def default_cylinder_g_widths() -> list[int]:
    """
    List the default widths of the cylinder learned closure G ladder.

    Returns:
        The widths 32, 64, 128 and 256.
    """
    return [32, 64, 128, 256]


def _reference_coeff_width(campaign: CampaignSpec) -> int:
    """Return the reference coefficient width of a campaign."""
    ref = campaign.reference
    return int(ref.coeff_width if ref.coeff_width is not None else ref.width)


def _reference_basis_width(campaign: CampaignSpec) -> int:
    """Return the reference basis width of a campaign."""
    ref = campaign.reference
    return int(ref.basis_width if ref.basis_width is not None else ref.width)


def _reference_rank(campaign: CampaignSpec) -> int:
    """Return the reference rank of a campaign."""
    ref = campaign.reference
    if ref.rank is not None:
        return int(ref.rank)
    return _reference_coeff_width(campaign) // 2


def _lr_width_for_mode(campaign: CampaignSpec, coeff_width: int) -> int | None:
    """
    Return the width that drives the learning rate.

    The ``basis_only`` and ``rank_only`` modes keep the reference width, so the rate
    stays fixed along their sweep.

    Args:
        campaign: The campaign spec.
        coeff_width: The coefficient width of the point.

    Returns:
        The width for the learning-rate rule.
    """
    if campaign.reference.scaling_mode in ("basis_only", "rank_only"):
        return _reference_coeff_width(campaign)
    return coeff_width


def build_scale_points_from_campaign(campaign: CampaignSpec) -> list[ScalePoint]:
    """
    Build the points of a campaign from its reference, axes and scaling mode.

    The mode picks the axis that the campaign sweeps. ``symmetric`` sweeps
    ``axes.width``. ``coeff_only`` sweeps ``axes.coeff_width`` and falls back to
    ``axes.width``. ``basis_only`` sweeps ``axes.basis_width``. ``rank_only`` sweeps
    ``axes.rank``.

    Args:
        campaign: The campaign spec.

    Returns:
        One point for each value of the swept axis, in order.

    Raises:
        ValueError: If the axis of the mode is empty, or the mode is unknown.
    """
    ref = campaign.reference
    coeff_ref = _reference_coeff_width(campaign)
    basis_ref = _reference_basis_width(campaign)
    rank_ref = _reference_rank(campaign)
    ref_lr_width = coeff_ref
    mode = ref.scaling_mode

    if mode == "symmetric":
        sweep = list(campaign.axes.width or [])
        if not sweep:
            raise ValueError("axes.width must not be empty for symmetric scaling")
        use_fixed_rank = ref.rank is not None
        return [
            scale_point_asymmetric(
                w,
                w,
                rank=rank_ref if use_fixed_rank else w // 2,
                ref_lr_width=ref_lr_width,
                ref_lr=ref.lr,
                rule=ref.lr_rule,
                lr_width=_lr_width_for_mode(campaign, w),
                scaling_mode="symmetric",
            )
            for w in sweep
        ]

    if mode == "coeff_only":
        sweep = list(campaign.axes.coeff_width or campaign.axes.width or [])
        if not sweep:
            raise ValueError(
                "axes.coeff_width or axes.width required for coeff_only scaling"
            )
        return [
            scale_point_asymmetric(
                cw,
                basis_ref,
                rank=rank_ref,
                ref_lr_width=ref_lr_width,
                ref_lr=ref.lr,
                rule=ref.lr_rule,
                lr_width=_lr_width_for_mode(campaign, cw),
                scaling_mode="coeff_only",
            )
            for cw in sweep
        ]

    if mode == "basis_only":
        sweep = list(campaign.axes.basis_width or [])
        if not sweep:
            raise ValueError("axes.basis_width required for basis_only scaling")
        return [
            scale_point_asymmetric(
                coeff_ref,
                bw,
                rank=rank_ref,
                ref_lr_width=ref_lr_width,
                ref_lr=ref.lr,
                rule=ref.lr_rule,
                lr_width=_lr_width_for_mode(campaign, coeff_ref),
                scaling_mode="basis_only",
            )
            for bw in sweep
        ]

    if mode == "rank_only":
        sweep = list(campaign.axes.rank or [])
        if not sweep:
            raise ValueError("axes.rank required for rank_only scaling")
        return [
            scale_point_asymmetric(
                coeff_ref,
                basis_ref,
                rank=p,
                ref_lr_width=ref_lr_width,
                ref_lr=ref.lr,
                rule=ref.lr_rule,
                lr_width=_lr_width_for_mode(campaign, coeff_ref),
                scaling_mode="rank_only",
            )
            for p in sweep
        ]

    raise ValueError(f"unknown scaling_mode: {mode!r}")


def hydra_overrides_for_point(
    point: ScalePoint,
    *,
    case: str = "flow_around_objects/cylinder",
    model: str = "learned_closure_mlp_g",
    task: str = "train_component",
    population: str = "G",
    run_dir: str | None = None,
    extra: list[str] | None = None,
) -> list[str]:
    """
    Build the Hydra overrides of one point.

    The learning-rate overrides ``optimizer.lr`` and ``optimizer.adamw_lr`` come after
    ``extra``, so they win over the ``fixed_overrides`` of the campaign. Muon uses
    ``lr`` for matrix parameters and ``adamw_lr`` for its AdamW fallback branch. Both
    follow the same ``reference.lr`` and ``lr_rule``, so the two branches stay matched
    along the ladder.

    Args:
        point: The point.
        case: The case, as ``<group>/<case>``.
        model: The model file.
        task: The training task.
        population: The equilibrium closure that the task trains.
        run_dir: The value of ``paths.run_dir``. ``None`` adds no override.
        extra: Overrides to add before the learning-rate overrides. ``None`` adds none.

    Returns:
        The overrides.
    """
    overrides = [
        f"case={case}",
        f"model={model}",
        f"task={task}",
        f"task.population={population}",
        render_override(COEFF_PREFIX, list(point.coeff_layers)),
        render_override(BASIS_PREFIX, list(point.basis_layers)),
    ]
    if run_dir is not None:
        overrides.append(f"paths.run_dir={run_dir}")
    if extra:
        overrides.extend(extra)
    # After extras: width-scaled LRs override any fixed adamw_lr / lr pins.
    overrides.append(render_override("optimizer.lr", point.learning_rate))
    overrides.append(render_override("optimizer.adamw_lr", point.learning_rate))
    return name_datasets_of_training(overrides)


def scale_point_from_manifest_entry(
    entry: ManifestEntry,
    manifest: CampaignManifest,
) -> ScalePoint:
    """
    Rebuild a point from a seed or cooldown entry of a manifest.

    Args:
        entry: The manifest entry.
        manifest: The manifest that holds the reference and the learning-rate rule.

    Returns:
        The point, labelled with the seed id of the entry.
    """
    ref = manifest.reference
    ref_lr_width = ref.coeff_width or ref.width
    lr_width = (
        ref_lr_width
        if ref.scaling_mode in ("basis_only", "rank_only")
        else entry.coeff_width
    )
    return scale_point_asymmetric(
        entry.coeff_width,
        entry.basis_width,
        rank=entry.rank,
        ref_lr_width=ref_lr_width,
        ref_lr=ref.lr,
        rule=ref.lr_rule,
        lr_width=lr_width,
        label=entry.seed_id,
        scaling_mode=ref.scaling_mode,
    )


def assert_resume_run_matches_scale_point(
    resume_dir: str | Path,
    point: ScalePoint,
) -> None:
    """
    Fail when a resume directory holds a different architecture than a point.

    Args:
        resume_dir: The Hydra run directory to resume from.
        point: The point that the job trains.

    Raises:
        ValueError: If the stored coefficient or basis layers differ from those of the
            point.
    """
    from neurde.runtime.resume import load_resolved_config

    method = load_resolved_config(resume_dir)["model"]["equilibrium_closure"]["G"][
        "method"
    ]
    for name, expected in (
        ("coeff_layers", list(point.coeff_layers)),
        ("basis_layers", list(point.basis_layers)),
    ):
        if method[name] != expected:
            raise ValueError(
                f"resume run {resume_dir!s} has {name} {method[name]!r} but "
                f"this job is {point.run_suffix} ({expected!r}). Pass the Hydra run "
                "directory from the same architecture, or omit --resume-from."
            )
