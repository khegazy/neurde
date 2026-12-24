# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the learned entropic DEQ scaling family: width ladders and its FLOP estimate.

``DeqScalePoint`` is a hidden width with its learning rate, and ``scale_point_deq``
builds one. The update network has the layers ``[input, w, w // 2, 1]``, and the FLOP
estimate grows with ``deq_max_iterations``.

This is a separate file because the DEQ shares no architecture code with the learned closure MLP.
``families/__init__.py`` registers it in the family table, and ``manifest.py`` imports
``DeqScalePoint``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from neurde.campaigns.common.overrides import name_datasets_of_training, render_override
from neurde.campaigns.scaling.capacity import DeqCapacity, PointCapacity
from neurde.campaigns.scaling.families.base import ScalingFamily
from neurde.campaigns.scaling.learned_closure_capacity import (
    LrRule,
    learning_rate_for_width,
)
from neurde.config.components.training import FlopEstimateConfig
from neurde.simulation.flop_formulas import estimate_deq_forward_flops

if TYPE_CHECKING:
    from neurde.campaigns.scaling.campaign_schema import CampaignSpec
    from neurde.campaigns.scaling.flop_planner import FlopPlan
    from neurde.campaigns.scaling.manifest import CampaignManifest, ManifestEntry

LAYERS_PREFIX = "model.collision.layer_widths"


@dataclass(frozen=True)
class DeqScalePoint:
    """
    One hidden width and learning rate of a learned entropic DEQ isoflop study.

    Args:
        hidden_width: The first hidden width of the update network.
        layer_widths: The layer sizes of the update network, from input to output.
        learning_rate: The learning rate of the point.
        label: The name of the point. An empty label gives ``hw<hidden_width>``.
        deq_max_iterations: The most iterations of the DEQ.
    """

    hidden_width: int
    layer_widths: tuple[int, ...]
    learning_rate: float
    label: str
    deq_max_iterations: int

    @property
    def width(self) -> int:
        """The primary analysis and plot axis: the hidden width."""
        return self.hidden_width

    @property
    def run_suffix(self) -> str:
        """The name of the run of the point: its label or ``hw<hidden_width>``."""
        return self.label or f"hw{self.hidden_width}"


def deq_layer_stack(width: int, *, input_dim: int) -> list[int]:
    """
    Build the layer sizes ``[input, width, width // 2, 1]`` of the update network.

    The shape matches ``configs/collision/entropic/learned/deq.yaml``. The output size
    is 1, a scalar α.

    Args:
        width: The first hidden width: an even integer of at least 8.
        input_dim: The input size of the update network: the feature channels of the collision
            plus the three DEQ hints.

    Returns:
        The four layer sizes.

    Raises:
        ValueError: If ``width`` is odd or below 8, or ``input_dim`` is below 1.
    """
    if width < 8 or width % 2 != 0:
        raise ValueError(f"hidden width must be an even integer >= 8, got {width!r}")
    if input_dim < 1:
        raise ValueError(f"input_dim must be positive, got {input_dim!r}")
    return [input_dim, width, width // 2, 1]


def deq_update_net_param_count(layer_widths: tuple[int, ...] | list[int]) -> int:
    """
    Count the parameters of the update network.

    The network is a GroupNorm and a stack of spectral-norm 1×1 convolutions, each with
    a bias. The GroupNorm adds a weight and a bias for each input channel.

    Args:
        layer_widths: The layer sizes, from input to output.

    Returns:
        The parameter count. A stack of fewer than two sizes has none.
    """
    layers = [int(x) for x in layer_widths]
    if len(layers) < 2:
        return 0
    # GroupNorm(1, C_in): weight + bias
    total = 2 * layers[0]
    for i in range(len(layers) - 1):
        total += layers[i] * layers[i + 1] + layers[i + 1]
    return total


def scale_point_deq(
    hidden_width: int,
    *,
    input_dim: int,
    deq_max_iterations: int = 10,
    ref_width: int = 64,
    ref_lr: float = 5e-4,
    rule: LrRule = "inv_width",
    label: str | None = None,
) -> DeqScalePoint:
    """
    Build a point of the learned entropic DEQ ladder.

    The layer sizes come from :func:`deq_layer_stack`, which raises ``ValueError`` for a
    width that is odd or below 8.

    Args:
        hidden_width: The first hidden width.
        input_dim: The input size of the update network.
        deq_max_iterations: The most iterations of the DEQ.
        ref_width: The width at which ``ref_lr`` applies.
        ref_lr: The learning rate at ``ref_width``.
        rule: The learning-rate rule.
        label: The name of the point. ``None`` gives ``hw<hidden_width>``.

    Returns:
        The point.
    """
    layers = tuple(deq_layer_stack(hidden_width, input_dim=input_dim))
    lr = learning_rate_for_width(
        hidden_width, ref_width=ref_width, ref_lr=ref_lr, rule=rule
    )
    return DeqScalePoint(
        hidden_width=hidden_width,
        layer_widths=layers,
        learning_rate=lr,
        label=label or f"hw{hidden_width}",
        deq_max_iterations=int(deq_max_iterations),
    )


class EntropicDEQFamily(ScalingFamily[DeqScalePoint]):
    """
    The scaling family of the learned entropic DEQ.

    Attributes:
        name: The family name, ``entropic_deq``.
    """

    name = "entropic_deq"

    def validate_campaign(self, campaign: CampaignSpec) -> None:
        """
        Check the sweep and the feature channels of the collision.

        Args:
            campaign: The campaign spec.

        Raises:
            ValueError: If neither ``axes.hidden_width`` nor ``axes.width`` is set, or
                ``training.collision_feature_channels`` is unset or below 1.
        """
        sweep = campaign.axes.hidden_width or campaign.axes.width
        if not sweep:
            raise ValueError(
                "axes.hidden_width or axes.width required for entropic_deq"
            )
        if campaign.training.collision_feature_channels is None:
            raise ValueError(
                "training.collision_feature_channels is required for entropic_deq "
                "(the input channels of the learned collision before the +3 DEQ hints)"
            )
        if int(campaign.training.collision_feature_channels) < 1:
            raise ValueError("training.collision_feature_channels must be positive")

    def _update_net_input_dim(self, campaign: CampaignSpec) -> int:
        """Return the update network input size: the channels plus three hints."""
        # DEQ concatenates alpha / residual / newton hints (+3).
        channels = campaign.training.collision_feature_channels
        if channels is None:
            raise ValueError("training.collision_feature_channels is required")
        return channels + 3

    def _reference_hidden_width(self, campaign: CampaignSpec) -> int:
        """Return the reference hidden width of a campaign."""
        ref = campaign.reference
        if ref.coeff_width is not None:
            return int(ref.coeff_width)
        return int(ref.width)

    def build_points(self, campaign: CampaignSpec) -> list[DeqScalePoint]:
        """
        Build the points of the campaign from its axes and reference.

        The sweep is ``axes.hidden_width``, or ``axes.width`` when that is unset.

        Args:
            campaign: The campaign spec.

        Returns:
            The points, in the order of the sweep.
        """
        ref = campaign.reference
        sweep = list(campaign.axes.hidden_width or campaign.axes.width or [])
        input_dim = self._update_net_input_dim(campaign)
        ref_width = self._reference_hidden_width(campaign)
        deq_iters = int(campaign.training.deq_max_iterations)
        return [
            scale_point_deq(
                w,
                input_dim=input_dim,
                deq_max_iterations=deq_iters,
                ref_width=ref_width,
                ref_lr=ref.lr,
                rule=ref.lr_rule,
            )
            for w in sweep
        ]

    def hydra_overrides_for_point(
        self,
        point: DeqScalePoint,
        *,
        case: str,
        model: str,
        task: str,
        population: str,
        run_dir: str | None = None,
        extra: list[str] | None = None,
    ) -> list[str]:
        """
        Build the Hydra overrides of one point.

        Args:
            point: The point.
            case: The case, as ``<group>/<case>``.
            model: The model file.
            task: The training task.
            population: Unused. Only the learned closure family reads it.
            run_dir: The value of ``paths.run_dir``. ``None`` adds no override.
            extra: Overrides to add before the learning-rate overrides. ``None`` adds
                none.

        Returns:
            The overrides.
        """
        del population  # learned-closure-only
        overrides = [
            f"case={case}",
            f"model={model}",
            f"task={task}",
            render_override(LAYERS_PREFIX, list(point.layer_widths)),
            f"model.collision.deq_max_iterations={point.deq_max_iterations}",
        ]
        if run_dir is not None:
            overrides.append(f"paths.run_dir={run_dir}")
        if extra:
            overrides.extend(extra)
        overrides.append(render_override("optimizer.lr", point.learning_rate))
        overrides.append(render_override("optimizer.adamw_lr", point.learning_rate))
        return name_datasets_of_training(overrides)

    def estimate_flops(self, point: DeqScalePoint, campaign: CampaignSpec) -> FlopPlan:
        """
        Estimate the training FLOPs of one optimizer step of a point.

        The forward FLOPs grow with ``deq_max_iterations``. The step adds the forward and
        backward FLOPs as the learned closure estimate does.

        Args:
            point: The point.
            campaign: The campaign spec.

        Returns:
            The estimate, before calibration. It has no forward breakdown.

        Raises:
            ValueError: If the global batch is too small for the world size and the
                accumulation.
        """
        from neurde.campaigns.scaling.flop_planner import FlopPlan

        training = campaign.training
        launcher = campaign.launcher
        world = max(1, int(launcher.nodes) * int(launcher.gpus_per_node))
        accum = max(1, int(training.gradient_accumulation_steps))
        per_rank_batch = int(training.global_batch_size) // (world * accum)
        if per_rank_batch < 1:
            raise ValueError(
                f"global_batch_size={training.global_batch_size} is too small for "
                f"world_size={world} and gradient_accumulation_steps={accum}"
            )
        n_sites = math.prod(int(x) for x in training.spatial_shape)
        n_spatial_points = per_rank_batch * n_sites
        learned_fwd = estimate_deq_forward_flops(
            point.layer_widths,
            n_spatial_points=n_spatial_points,
            lattice_q=int(training.lattice_q),
            deq_max_iterations=point.deq_max_iterations,
        )
        pred_length = max(1, int(training.pred_length))
        cfg = FlopEstimateConfig(
            backward_multiplier=float(campaign.compute.backward_multiplier),
            train_step_forward_multiplier=float(
                campaign.compute.train_step_forward_multiplier
            ),
        )
        forward = int(learned_fwd * cfg.train_step_forward_multiplier)
        backward = int(learned_fwd * pred_length * cfg.backward_multiplier)
        train_step = forward + backward
        passes = max(1, int(training.gradient_accumulation_steps))
        return FlopPlan(
            flops_per_optimizer_step=int(train_step * passes),
            n_spatial_points=n_spatial_points,
            n_parameters=deq_update_net_param_count(point.layer_widths),
            forward_breakdown=None,
        )

    def point_from_manifest_entry(
        self,
        entry: ManifestEntry,
        manifest: CampaignManifest,
    ) -> DeqScalePoint:
        """
        Rebuild a point from a seed or cooldown entry of a manifest.

        Args:
            entry: The manifest entry.
            manifest: The manifest.

        Returns:
            The point.

        Raises:
            ValueError: If the entry has no DEQ capacity.
        """
        capacity = entry.capacity
        if not isinstance(capacity, DeqCapacity):
            raise ValueError(
                f"manifest entry {entry.seed_id!r} has no entropic_deq capacity"
            )
        ref = manifest.reference
        return scale_point_deq(
            entry.width if entry.hidden_width is None else entry.hidden_width,
            input_dim=capacity.collision_feature_channels + 3,
            deq_max_iterations=capacity.deq_max_iterations,
            ref_width=ref.width,
            ref_lr=ref.lr,
            rule=ref.lr_rule,
            label=entry.seed_id,
        )

    def assert_resume_matches(
        self, resume_dir: str | Path, point: DeqScalePoint
    ) -> None:
        """
        Fail when a resume directory holds a different update network than a point.

        Args:
            resume_dir: The Hydra run directory to resume from.
            point: The point that the job trains.

        Raises:
            ValueError: If the stored ``layer_widths`` differ from those of the point.
        """
        from neurde.runtime.resume import load_resolved_config

        stored = load_resolved_config(resume_dir)["model"]["collision"]["layer_widths"]
        expected = list(point.layer_widths)
        if stored != expected:
            raise ValueError(
                f"resume run {resume_dir!s} has layer_widths {stored!r} but "
                f"this job is {point.run_suffix} ({expected!r}). Pass the Hydra run "
                "directory from the same architecture, or omit --resume-from."
            )

    def capacity(self, point: DeqScalePoint) -> PointCapacity:
        """
        Give the manifest columns of a point.

        Args:
            point: The point.

        Returns:
            The columns. The coefficient width, the basis width and the hidden width
            equal the hidden width, and the rank is 1.
        """
        return PointCapacity(
            width=point.width,
            coeff_width=point.hidden_width,
            basis_width=point.hidden_width,
            rank=1,
            hidden_width=point.hidden_width,
            detail=DeqCapacity(
                layer_widths=list(point.layer_widths),
                deq_max_iterations=point.deq_max_iterations,
                collision_feature_channels=point.layer_widths[0] - 3,
            ),
        )
