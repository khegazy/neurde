# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Fit the loss surface of a scaling campaign over parameters and steps.

The surface is ``L(N, D) = E + A / N^alpha + B / D^beta``. ``fit_surface_from_rows``
fits the surface to the cooldown export rows with the ``vpnls`` package.
``eval_vpnls_surface`` evaluates a fit. ``VpnlsFitResult`` is the record that the fit
script writes as JSON and the plots read.

This is a separate file from ``approach2_fit.py`` because it needs the optional
``vpnls`` package, which ``_require_vpnls`` imports on first use. ``plots/prepared.py``
and ``plots/isoflop_figure.py`` import its result type.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from numpy.typing import NDArray

VpnlsMethod = Literal["grid", "scipy", "jax"]


class _VpnlsResult(Protocol):
    """The fields of ``vpnls.api.fit_vpnls``'s result that are read here."""

    alpha: float
    beta: float
    E: float
    A: float
    B: float
    rss: float


class _FitVpnls(Protocol):
    def __call__(
        self,
        n_params: NDArray[np.float64],
        steps: NDArray[np.float64],
        loss_vals: NDArray[np.float64],
        /,
        *,
        method: VpnlsMethod,
        resolution: float,
        loss: object | None,
    ) -> _VpnlsResult: ...


@dataclass
class VpnlsFitResult:
    """
    The coefficients of a fitted loss surface.

    The surface is ``L(N, D) = E + A / N^alpha + B / D^beta``. ``N`` is the parameter
    count over ``n_parameters_scale`` and ``D`` is the global step over
    ``n_steps_scale``.

    Args:
        alpha: The exponent of ``N``.
        beta: The exponent of ``D``.
        E: The constant term of the surface.
        A: The coefficient of the ``N`` term.
        B: The coefficient of the ``D`` term.
        rss: The residual sum of squares that the solver reports.
        method: The solver: ``grid``, ``scipy`` or ``jax``.
        n_points: The number of export rows that the fit used.
        n_parameters_scale: The divisor of the parameter counts.
        n_steps_scale: The divisor of the global steps.
    """

    alpha: float
    beta: float
    E: float
    A: float
    B: float
    rss: float
    method: str
    n_points: int
    n_parameters_scale: float
    n_steps_scale: float

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the fit to a plain dictionary.

        Returns:
            The dictionary.
        """
        return asdict(self)


def load_vpnls_fit(path: str | Path) -> VpnlsFitResult:
    """
    Read a VPNLS fit from the JSON file that ``fit_scaling_vpnls.py`` writes.

    Args:
        path: The JSON file. A leading ``~`` expands to the home directory.

    Returns:
        The fit.
    """
    data = json.loads(Path(path).expanduser().read_text())
    return VpnlsFitResult(**data)


def eval_vpnls_surface(
    fit: VpnlsFitResult,
    n_parameters: np.ndarray,
    global_steps: np.ndarray,
) -> np.ndarray:
    """
    Evaluate the fitted surface at raw parameter counts and steps.

    The function divides the inputs by the scales of the fit and keeps them above the
    smallest positive float.

    Args:
        fit: The fitted surface.
        n_parameters: The parameter counts, unscaled.
        global_steps: The global steps, unscaled. The shape matches ``n_parameters``.

    Returns:
        The loss at each pair, with the shape of the inputs.
    """
    n_scale = float(fit.n_parameters_scale)
    d_scale = float(fit.n_steps_scale)
    n = np.asarray(n_parameters, dtype=np.float64) / n_scale
    d = np.asarray(global_steps, dtype=np.float64) / d_scale
    n = np.maximum(n, np.finfo(np.float64).tiny)
    d = np.maximum(d, np.finfo(np.float64).tiny)
    return fit.E + fit.A / np.power(n, fit.alpha) + fit.B / np.power(d, fit.beta)


def _require_vpnls() -> tuple[_FitVpnls, Callable[[float], object]]:
    """Import vpnls, or raise an ImportError that names the extra."""
    try:
        from vpnls.api import fit_vpnls, huber  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "vpnls is required for scaling law fits. Install with: "
            "uv sync --extra scaling"
        ) from exc
    return fit_vpnls, huber


def fit_surface_from_rows(
    rows: list[dict[str, Any]],
    *,
    method: VpnlsMethod = "grid",
    resolution: float = 0.01,
    loss: str = "huber",
    huber_delta: float = 1e-3,
    n_scale: float = 1e6,
    d_scale: float = 1.0,
) -> VpnlsFitResult:
    """
    Fit ``L(N, D) = E + A / N^alpha + B / D^beta`` to the cooldown export rows.

    ``N`` is the parameter count. ``D`` is the global step at the isoflop endpoint,
    which plays the part of the token count. A row is usable when its status is ``ok``
    and it has ``n_parameters_planned``, ``global_step`` and ``valid_loss``. The
    function imports the ``vpnls`` package and raises ``ImportError`` if it is missing.

    Args:
        rows: The rows of the export CSV, one dictionary for each cooldown.
        method: The solver: ``grid``, ``scipy`` or ``jax``.
        resolution: The ``resolution`` that the solver receives.
        loss: ``huber`` fits with the Huber loss. Any other value uses the solver
            default.
        huber_delta: The delta of the Huber loss.
        n_scale: The divisor of the parameter counts.
        d_scale: The divisor of the global steps.

    Returns:
        The fit.

    Raises:
        ValueError: If fewer than 3 rows are usable.
    """
    fit_vpnls, huber_fn = _require_vpnls()

    usable = [
        r
        for r in rows
        if r.get("status") == "ok"
        and r.get("n_parameters_planned") is not None
        and r.get("global_step") is not None
        and r.get("valid_loss") is not None
    ]
    if len(usable) < 3:
        raise ValueError(
            f"need at least 3 ok cooldown rows for VPNLS, got {len(usable)}"
        )

    n_params = np.array(
        [float(r["n_parameters_planned"]) / n_scale for r in usable],
        dtype=np.float64,
    )
    steps = np.array(
        [float(r["global_step"]) / d_scale for r in usable],
        dtype=np.float64,
    )
    loss_vals = np.array([float(r["valid_loss"]) for r in usable], dtype=np.float64)

    loss_fn = huber_fn(huber_delta) if loss == "huber" else None
    result = fit_vpnls(
        n_params,
        steps,
        loss_vals,
        method=method,
        resolution=resolution,
        loss=loss_fn,
    )

    return VpnlsFitResult(
        alpha=float(result.alpha),
        beta=float(result.beta),
        E=float(result.E),
        A=float(result.A),
        B=float(result.B),
        rss=float(result.rss),
        method=method,
        n_points=len(usable),
        n_parameters_scale=n_scale,
        n_steps_scale=d_scale,
    )
