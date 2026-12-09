# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Gradient clipping with ZClip-style thresholds from an EMA of the gradient norm.

``AdaptiveGradientClipper`` clips the gradients of a model to a threshold that follows
the running mean and variance of the gradient norm. It also applies an optional static
``max_grad_norm``. ``gradient_norm`` measures the global norm.

It is a separate file from ``gradient_clipping.py``. That file holds the clipper as the
trainer's ``clipping`` member and adds the tracker statistics and the checkpoint
restore. The clipper has no distributed logic: it reads the gradients on the rank that
calls it.

References:
- [@ZClip2025]
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch
from torch.nn.utils import clip_grads_with_norm_, get_total_norm

from neurde.config.components.training import GradientClippingConfig

if TYPE_CHECKING:
    from neurde.logging import NeurdeProcessLog
    from neurde.logging.experiment import LoggerClass


def gradient_norm(model: torch.nn.Module) -> torch.Tensor:
    """
    Return the global L2 norm of the gradients of a model.

    Args:
        model: The module whose parameters hold the gradients. A parameter with no
            gradient does not count.

    Returns:
        The norm as a scalar tensor, from one fused reduction.
    """
    return get_total_norm([p.grad for p in model.parameters() if p.grad is not None])


class AdaptiveGradientClipper:
    """
    A gradient clipper with an adaptive threshold and an optional static limit.

    The clipper collects the first ``warmup_steps`` positive finite norms. It then sets
    ``mean`` and ``var`` from them and updates both as an EMA with factor ``alpha``. In
    ``zscore`` mode a norm whose z-score exceeds ``z_thresh`` clips to a threshold that
    ``clip_option`` picks. In ``percentile`` mode a norm above ``mean + z_thresh * std``
    clips to that value. A static ``max_grad_norm`` clips first. It also applies during
    warmup and when ``enabled`` is False.

    Args:
        cfg: The ``task.train.gradient_clipping`` config. The clipper copies its fields
            to attributes of the same names.

    Attributes:
        mean: The EMA of the gradient norm. NaN until warmup ends.
        var: The EMA of the variance of the gradient norm. NaN until warmup ends.
        buffer: The norms collected during warmup.
        initialized: True once warmup has set ``mean`` and ``var``.
        clips_per_log_interval: Clips since the last :meth:`reset_log_interval_stats`.
    """

    mean: float
    var: float

    def __init__(self, cfg: GradientClippingConfig) -> None:
        self.alpha = cfg.alpha
        self.z_thresh = cfg.z_thresh
        self.max_grad_norm = cfg.max_grad_norm
        self.eps = cfg.eps
        self.warmup_steps = cfg.warmup_steps
        self.mode = cfg.mode
        self.clip_option = cfg.clip_option
        self.clip_factor = cfg.clip_factor
        self.skip_update_on_spike = cfg.skip_update_on_spike
        self.enabled = cfg.enabled

        # Initialize state
        self.buffer = []
        self.initialized = False
        self.mean = math.nan
        self.var = math.nan
        self.clips_per_log_interval = 0

    def reset_state(self) -> None:
        """Reset the running statistics and keep the configuration."""
        self.buffer = []
        self.initialized = False
        self.mean = math.nan
        self.var = math.nan
        self.clips_per_log_interval = 0

    def reset_log_interval_stats(self) -> None:
        """
        Reset the clip count of the log interval.

        Call it when a new logging interval starts.
        """
        self.clips_per_log_interval = 0

    def _initialize_ema(self) -> None:
        """Set the EMA mean and variance from the warmup buffer."""
        # Filter out any non-finite values that may have slipped through
        valid_buffer = [x for x in self.buffer if math.isfinite(x)]
        if len(valid_buffer) == 0:
            # Fallback: use a reasonable default if all values were invalid
            self.mean = 1.0
            self.var = 0.01
            self.initialized = True
            self.buffer = []
            return

        self.mean = sum(valid_buffer) / len(valid_buffer)
        self.var = max(
            sum((x - self.mean) ** 2 for x in valid_buffer) / len(valid_buffer),
            self.eps,
        )
        self.initialized = True
        self.buffer = []

    def _update_ema(self, grad_norm: float) -> None:
        """Update the EMA mean and variance with a gradient norm."""
        # Store old mean before updating (needed for correct variance update)
        old_mean = self.mean
        # Update mean
        self.mean = self.alpha * self.mean + (1 - self.alpha) * grad_norm
        # Update variance using the OLD mean (this is the correct formula for EMA variance)
        # Using the new mean would be incorrect and cause numerical issues
        self.var = (
            self.alpha * self.var + (1 - self.alpha) * (grad_norm - old_mean) ** 2
        )
        # Ensure variance never becomes negative or too small
        self.var = max(self.var, self.eps)
        # Ensure mean and var remain finite
        if not math.isfinite(self.mean):
            self.mean = old_mean  # Revert if update produced non-finite
        if not math.isfinite(self.var):
            self.var = max(self.var if math.isfinite(self.var) else self.eps, self.eps)

    def _compute_positive_zscore(self, grad_norm: float) -> tuple[float, float]:
        """Return the z-score of a gradient norm, and the standard deviation."""
        # Ensure stats are finite before computing
        if not (math.isfinite(self.mean) and math.isfinite(self.var) and self.var >= 0):
            # Fallback to safe defaults
            return 0.0, math.sqrt(self.eps)
        std = math.sqrt(self.var)
        z = (grad_norm - self.mean) / (std + self.eps)
        # Ensure z-score is finite
        if not math.isfinite(z):
            z = 0.0
        return z, std

    def _compute_clip_val(self, grad_norm: float) -> float | None:
        """Return the adaptive threshold for a gradient norm, or None for no clip."""
        # Validate that stats are finite before using them
        if not (math.isfinite(self.mean) and math.isfinite(self.var) and self.var >= 0):
            # If stats are corrupted, fall back to max_grad_norm or return None
            return self.max_grad_norm if self.max_grad_norm is not None else None

        std = math.sqrt(self.var)

        if self.mode == "percentile":
            # Always clip to a threshold computed as: EMA mean + (z_thresh × std)
            threshold = self.mean + self.z_thresh * std
            if grad_norm > threshold:
                return threshold
        elif self.mode == "zscore":
            # Compute the z-score for the current gradient norm
            z, std = self._compute_positive_zscore(grad_norm)
            if z > self.z_thresh:
                if self.clip_option == "adaptive_scaling":
                    eta = (
                        z / self.z_thresh
                    )  # This rescaling ratio imposes a greater penalty on large outliers
                    threshold = self.mean + (self.z_thresh * std) / eta
                    return threshold * self.clip_factor
                elif self.clip_option == "mean":
                    return self.mean

        return None  # No clipping needed

    def _effective_clip(self, clip_val: float | None, total_norm: float) -> float:
        """
        Return the threshold to clip to.

        The adaptive value, or the norm itself when there is none. A value that is not
        positive and finite falls back to ``max_grad_norm``, then to the norm.

        Returns:
            The threshold, a positive finite number.
        """
        fallback = total_norm if math.isfinite(total_norm) and total_norm > 0 else 1.0
        adaptive = clip_val if clip_val is not None else total_norm
        if not math.isfinite(adaptive) or adaptive <= 0:
            adaptive = (
                self.max_grad_norm if self.max_grad_norm is not None else fallback
            )
        return adaptive if math.isfinite(adaptive) and adaptive > 0 else fallback

    def _clip_to_max_norm(
        self,
        model: torch.nn.Module,
        total: torch.Tensor,
        *,
        what: str,
        logger: NeurdeProcessLog | LoggerClass,
    ) -> bool:
        """Scale the gradients down to ``max_grad_norm`` if they exceed it."""
        assert self.max_grad_norm is not None
        total_norm = total.item()
        if total_norm <= self.max_grad_norm:
            return False
        clip_grads_with_norm_(model.parameters(), self.max_grad_norm, total)
        self.clips_per_log_interval += 1
        logger.info("%s: norm=%.4f, threshold=%s", what, total_norm, self.max_grad_norm)
        return True

    def step(
        self, model: torch.nn.Module, *, logger: NeurdeProcessLog | LoggerClass
    ) -> float:
        """
        Clip the gradients of a model in place.

        The static limit comes first. After warmup, a norm above it ends the step.
        Otherwise the adaptive threshold clips, and the EMA takes the clipped value or
        the norm. A non-finite norm feeds neither the clip nor the EMA. With
        ``skip_update_on_spike`` a clipped step does not update the EMA.

        Args:
            model: The module whose gradients the clipper scales.
            logger: Receives one line for each clip and a warning for a skipped EMA
                update.

        Returns:
            The total gradient norm before clipping, for monitoring.
        """
        total = gradient_norm(model)
        total_norm = total.item()

        if not self.enabled:
            if self.max_grad_norm is not None:
                self._clip_to_max_norm(
                    model, total, what="Static clipping", logger=logger
                )
            return total_norm

        # A non-finite norm is the trainer's to report; it feeds neither clip nor EMA.
        if not math.isfinite(total_norm):
            return total_norm

        # During warmup the norms are collected for the EMA; ``max_grad_norm`` still
        # bounds the gradients.
        if not self.initialized:
            if total_norm > 0:
                self.buffer.append(total_norm)
            if len(self.buffer) >= self.warmup_steps:
                self._initialize_ema()
                logger.info(
                    "Adaptive clipper initialized after %s steps. "
                    "Initial mean=%.4f, var=%.4f",
                    self.warmup_steps,
                    self.mean,
                    self.var,
                )
            if self.max_grad_norm is not None:
                self._clip_to_max_norm(
                    model, total, what="Max norm clipping (warmup)", logger=logger
                )
            return total_norm

        if self.max_grad_norm is not None and self._clip_to_max_norm(
            model, total, what="Max norm clipping", logger=logger
        ):
            return total_norm

        clip_val = self._compute_clip_val(total_norm)
        effective_clip = self._effective_clip(clip_val, total_norm)
        clip_grads_with_norm_(model.parameters(), effective_clip, total)

        if clip_val is not None:
            z_score, std = self._compute_positive_zscore(total_norm)
            self.clips_per_log_interval += 1
            logger.info(
                "Adaptive clipping: norm=%.4f, z_score=%.2f, "
                "threshold=%.4f, ema_mean=%.4f, ema_std=%.4f",
                total_norm,
                z_score,
                effective_clip,
                self.mean,
                std,
            )

        # The EMA takes the effective norm: the clip value, or the norm itself.
        if not (clip_val is not None and self.skip_update_on_spike):
            ema_update_value = clip_val if clip_val is not None else total_norm
            if math.isfinite(ema_update_value):
                self._update_ema(ema_update_value)
            else:
                logger.warning(
                    "Skipping EMA update with non-finite value: %s", ema_update_value
                )

        return total_norm

    def stats_for_logging(
        self,
        warn: bool = False,
        logger: NeurdeProcessLog | LoggerClass | None = None,
    ) -> dict[str, float | int]:
        """
        Return the clipper's statistics for the tracker.

        The clip count is always included. The EMA mean and standard deviation are
        included only when adaptive clipping is enabled and initialized.

        Args:
            warn: If True, log a warning when the statistics are invalid.
            logger: Receives the warning. With None the method logs nothing.

        Returns:
            The values under ``gradient_clipping/clip_count_per_log_interval``,
            ``gradient_clipping/ema_mean`` and ``gradient_clipping/ema_std``.
        """
        out = {
            "gradient_clipping/clip_count_per_log_interval": (
                self.clips_per_log_interval
            )
        }

        if not self.enabled:
            # Fixed clipping only: log clip count, no adaptive stats
            return out

        if (
            self.initialized
            and math.isfinite(self.mean)
            and math.isfinite(self.var)
            and self.var >= 0
        ):
            ema_mean = self.mean
            ema_std = float(max(self.var, self.eps) ** 0.5)
            if math.isfinite(ema_mean) and math.isfinite(ema_std):
                out["gradient_clipping/ema_mean"] = ema_mean
                out["gradient_clipping/ema_std"] = ema_std
            elif warn and logger is not None:
                logger.warning(
                    "EMA stats became non-finite during computation; logging clip count only"
                )
        elif warn and logger is not None and self.enabled:
            logger.warning(
                "Adaptive clipper not initialized or stats invalid; logging clip count only"
            )

        return out

    def state_dict(self) -> dict[str, Any]:
        """
        Return the full state of the clipper, for a checkpoint.

        Returns:
            The runtime state (``buffer``, ``initialized``, ``mean``, ``var`` and
            ``clips_per_log_interval``) and a copy of the configuration.
        """
        return {
            "buffer": self.buffer.copy(),  # Copy to avoid mutation issues
            "initialized": self.initialized,
            "mean": self.mean,
            "var": self.var,
            "clips_per_log_interval": self.clips_per_log_interval,
            # Configuration parameters (useful for validation on load)
            "alpha": self.alpha,
            "z_thresh": self.z_thresh,
            "max_grad_norm": self.max_grad_norm,
            "eps": self.eps,
            "warmup_steps": self.warmup_steps,
            "mode": self.mode,
            "clip_option": self.clip_option,
            "clip_factor": self.clip_factor,
            "skip_update_on_spike": self.skip_update_on_spike,
            "enabled": self.enabled,
        }

    def load_state_dict(
        self, state_dict: dict[str, Any], strict: bool = True
    ) -> tuple[list[str], list[str]]:
        """
        Load the clipper state from a state dictionary.

        An unexpected key does not raise. The method returns it.

        Args:
            state_dict: The clipper state that :meth:`state_dict` returns.
            strict: If True, a configuration value that differs from the current one
                raises. If False, the method loads only the runtime state.

        Returns:
            The missing keys and the unexpected keys. The first list is empty, because a
            missing runtime key raises.

        Raises:
            KeyError: If a runtime key is missing from ``state_dict``.
            ValueError: If ``strict`` is True and a saved configuration value differs
                from the current one.
        """
        missing_keys = []
        unexpected_keys = []

        # Define expected keys
        runtime_keys = {
            "buffer",
            "initialized",
            "mean",
            "var",
            "clips_per_log_interval",
        }
        config_keys = {
            "alpha",
            "z_thresh",
            "max_grad_norm",
            "eps",
            "warmup_steps",
            "mode",
            "clip_option",
            "clip_factor",
            "skip_update_on_spike",
            "enabled",
        }
        expected_keys = runtime_keys | config_keys

        # Check for unexpected keys
        for key in state_dict:
            if key not in expected_keys:
                unexpected_keys.append(key)

        # Check for missing runtime keys (config keys are optional)
        required_runtime_keys = {
            "buffer",
            "initialized",
            "mean",
            "var",
            "clips_per_log_interval",
        }
        for key in required_runtime_keys:
            if key not in state_dict:
                missing_keys.append(key)

        if missing_keys:
            raise KeyError(f"Missing required keys in state_dict: {missing_keys}")

        # Validate configuration parameters if strict mode
        if strict:
            config_mismatches = []
            for key in config_keys:
                if key in state_dict:
                    current_val = getattr(self, key)
                    saved_val = state_dict[key]
                    if current_val != saved_val:
                        config_mismatches.append(
                            f"{key}: current={current_val}, saved={saved_val}"
                        )

            if config_mismatches:
                raise ValueError(
                    f"Adaptive gradient clipper configuration mismatch when loading checkpoint. "
                    f"Mismatches: {config_mismatches}. "
                    f"Use strict=False to ignore config differences and only load runtime state."
                )

        # Load runtime state
        self.buffer = (
            state_dict["buffer"].copy()
            if isinstance(state_dict["buffer"], list)
            else list(state_dict["buffer"])
        )
        self.initialized = state_dict["initialized"]
        self.mean = state_dict["mean"]
        self.var = state_dict["var"]
        self.clips_per_log_interval = state_dict["clips_per_log_interval"]

        return missing_keys, unexpected_keys
