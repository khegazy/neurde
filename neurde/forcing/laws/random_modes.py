# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``random_modes`` forcing law: a random force in a few Fourier modes.

The module registers the law and holds its coefficient process, its modes and its carry.
One law to a file is the convention of ``forcing/laws/``. The checks of its carry are
specific to this law, so they sit here and not in ``law.py``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, override

import numpy as np
import torch

from neurde.config.components.forcing import RandomModesForcingTermConfig
from neurde.forcing.law import ForcingLaw, ForcingState
from neurde.forcing.registry import register_forcing
from neurde.utils.scalar import as_float, as_int

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.physics_schemes.base.physics import BasePhysics


@register_forcing("random_modes")
class RandomModesForcingTerm(ForcingLaw[RandomModesForcingTermConfig]):
    """
    A random acceleration in low Fourier modes, as a conservative momentum source.

    Each retained canonical wavevector stands for its positive and negative Fourier
    pair. Its real and imaginary vector coefficients follow the exact finite-time
    transition of independent Ornstein-Uhlenbeck processes. The law projects them
    perpendicular to the wavevector.

    ``variance`` is the stationary acceleration-squared variance of each real
    coefficient before that projection. ``correlation_time`` uses the active solver
    time. The law does not rescale the coefficients to impose an exact instantaneous
    power or RMS acceleration. ``maximum_mode`` is the radius in integer Fourier-mode
    space. It matches the convention of the HIT initial conditions of Neurde.

    On a complete global periodic grid, before the carrier-weighted mean correction, the
    expected spatial mean of the squared acceleration is
    ``4 * mode_pairs * (dimension - 1) * variance``. This variance is not a prescribed
    power, Reynolds number or instantaneous RMS target.

    The low-mode coefficient processes, the solenoidal projection and the direct
    physical-space Fourier sum adapt [@Eswaran1988], as [@Chouippe2015] describes
    them. Both advance the OU process with a
    first-order finite-difference rule. Neurde uses the exact finite-time OU transition.
    That preserves the stationary coefficient variance for any step. The
    carrier-weighted zero-net-momentum correction is also an adaptation of Neurde.

    The transition from accepted state ``n`` to ``n + 1`` keys its innovation by
    ``(seed, n, batch)``. A rejected retry therefore reuses the same draw.

    The physical-space sum is one matrix product over per-axis phase tables,
    ``cos(k . x)`` and ``sin(k . x)`` split along the first axis. The law never forms an
    array of modes times local grid. It computes the sum once for each coefficient
    state. The source and the half-step velocity share it.

    Published HIT evidence is three-dimensional. The two-dimensional support is
    numerical. Rectangular domains work, but the law does not claim them statistically
    isotropic.

    Args:
        context: The context of the run.
        physics: The physics of the run.
        config: The ``random_modes`` config. Its ``correlation_time`` is in the active
            solver time, and its ``seed`` keys the draws.

    Attributes:
        stateful: ``True``. The Ornstein-Uhlenbeck coefficients evolve with the rollout,
            so a continued trajectory must be handed the state that it left off with.
        innovation_block: The number of accepted steps whose innovations the law draws
            and uploads together.
        mode_indices: The signed integer Fourier index of each retained mode, an
            ``int64`` tensor of shape ``(modes, D)``.
        wavevectors: The wavevector of each retained mode, of shape ``(modes, D)``.
        first_axis_cos: The cosine of the phase of each mode along the first axis, of
            shape ``(n_0, modes)`` for ``n_0`` local cells on that axis.
        first_axis_sin: The sine of the same phase, of the same shape.
        plane_basis: The cosine and negative sine of the phase of each mode on the other
            axes, scaled by 2, of shape ``(2 * modes, cells / n_0)``.

    References:
        Implemented method:
            - [@Uhlenbeck1930]: The OU process.
            - [@Eswaran1988]: The forcing of the low-mode coefficients.
            - [@Chouippe2015]: The description of that forcing that the class adapts.
        Related prescribed-power method, not implemented here:
            - [@Alvelius1999]
            - [@tenCate2006]
    """

    # The Ornstein-Uhlenbeck coefficients evolve with the rollout, so a
    # continued trajectory must be handed the state it left off with.
    stateful = True
    innovation_block = 64

    mode_indices: torch.Tensor
    wavevectors: torch.Tensor
    first_axis_cos: torch.Tensor
    first_axis_sin: torch.Tensor
    plane_basis: torch.Tensor

    def __init__(
        self,
        context: NeurdeContext,
        physics: BasePhysics[Any],
        config: RandomModesForcingTermConfig,
    ) -> None:
        super().__init__(context, physics, config)
        self._reconstruction: tuple[torch.Tensor, torch.Tensor] | None = None
        self._innovations: tuple[int, torch.Tensor] | None = None

    def spatial_update(self) -> None:
        """
        Rebuild the modes and the phase tables from the active discretization.

        The method also drops the cached reconstruction and innovations. The mode
        selection raises ``ValueError`` when ``maximum_mode`` is not below every grid
        Nyquist mode or selects no mode.

        Raises:
            ValueError: If the grid is not two- or three-dimensional, or if the local
                brick does not fit inside the global grid.
        """
        dimension = self.context.grid.D
        if dimension not in (2, 3):
            raise ValueError("random_modes forcing supports two or three dimensions.")
        geometry = self.context.geometry
        if any(
            start + size > total
            for start, size, total in zip(
                geometry.local_start, geometry.local_shape, geometry.global_shape
            )
        ):
            raise ValueError("local_start + local_shape must fit inside global_shape.")

        mode_indices, wavevectors = self._make_modes(self.config.maximum_mode)
        self.replace_derived_buffer(
            "mode_indices",
            torch.tensor(mode_indices, dtype=torch.int64, device=self.numeric.device),
        )
        self.replace_derived_buffer("wavevectors", self.numeric.tensor(wavevectors))
        coordinates = [
            self.numeric.arange(start, start + size) * length / total
            for start, size, total, length in zip(
                geometry.local_start,
                geometry.local_shape,
                geometry.global_shape,
                geometry.domain_lengths,
            )
        ]
        first_phase = coordinates[0][:, None] * self.wavevectors[:, 0]
        self.replace_derived_buffer("first_axis_cos", torch.cos(first_phase))
        self.replace_derived_buffer("first_axis_sin", torch.sin(first_phase))
        plane_phase = torch.zeros(
            (self.wavevectors.shape[0], *([1] * (dimension - 1))),
            dtype=self.wavevectors.dtype,
            device=self.wavevectors.device,
        )
        for axis in range(1, dimension):
            extent = [1] * (dimension - 1)
            extent[axis - 1] = coordinates[axis].shape[0]
            wavenumber = self.wavevectors[:, axis].reshape(-1, *([1] * (dimension - 1)))
            plane_phase = plane_phase + wavenumber * coordinates[axis].reshape(extent)
        plane_phase = plane_phase.reshape(plane_phase.shape[0], -1)
        self.replace_derived_buffer(
            "plane_basis",
            2 * torch.cat((torch.cos(plane_phase), -torch.sin(plane_phase))),
        )
        self._reconstruction = None
        self._innovations = None

    def _make_modes(
        self, maximum_mode: float
    ) -> tuple[list[tuple[int, ...]], list[tuple[float, ...]]]:
        dimension = self.context.grid.D
        geometry = self.context.geometry
        global_shape = geometry.global_shape
        domain_lengths = geometry.domain_lengths
        if maximum_mode >= min(size / 2 for size in global_shape):
            raise ValueError("maximum_mode must be below every grid Nyquist mode.")
        mode_limit = math.floor(maximum_mode)
        signed_ranges = [range(-mode_limit, mode_limit + 1)] * dimension
        indices = []
        wavevectors = []
        tolerance = 64 * math.ulp(maximum_mode)
        for mode in itertools.product(*signed_ranges):
            first_nonzero = next((value for value in mode if value), 0)
            if first_nonzero <= 0:
                continue
            if math.sqrt(sum(value * value for value in mode)) > (
                maximum_mode + tolerance
            ):
                continue
            wavevector = tuple(
                2 * math.pi * index / length
                for index, length in zip(mode, domain_lengths)
            )
            indices.append(mode)
            wavevectors.append(wavevector)
        if not indices:
            raise ValueError("maximum_mode selects no nonzero, non-Nyquist modes.")
        return indices, wavevectors

    def _validate_layout(self, carrier: torch.Tensor, velocity: torch.Tensor) -> None:
        self.check_layout(carrier, velocity)
        if tuple(velocity.shape[2:]) != self.context.geometry.local_shape:
            raise ValueError("momentum carrier and velocity layouts do not match.")
        if (
            velocity.dtype != self.wavevectors.dtype
            or velocity.device != self.wavevectors.device
        ):
            raise ValueError(
                "forcing term and observables must use the same dtype and device."
            )
        if carrier.dtype != velocity.dtype or carrier.device != velocity.device:
            raise ValueError(
                "momentum carrier and velocity must share dtype and device."
            )

    def _step_as_int(self, step: int | torch.Tensor) -> int:
        if isinstance(step, torch.Tensor) and (
            step.is_floating_point() or step.dtype == torch.bool
        ):
            raise ValueError("forcing step tensor must use an integer dtype.")
        if isinstance(step, torch.Tensor) and step.numel() > 1:
            raise ValueError(
                "a random-mode forcing is driven by the step, which the samples of a "
                "batch must share; they are at steps "
                f"{step.flatten().tolist()}"
            )
        value = as_int(step)
        if value < 0:
            raise ValueError("forcing step must be a nonnegative integer.")
        return value

    @override
    def reads_step(self) -> bool:
        return True

    def validate_time_step(self, dt: float | torch.Tensor) -> None:
        """
        Check that the step size is a finite, nonnegative scalar.

        The check raises ``ValueError`` for any other ``dt``.

        Args:
            dt: The step size, in the active solver time.
        """
        self._checked_step_size(dt)

    def _checked_step_size(self, dt: float | torch.Tensor) -> float:
        """*dt* as a host float; it must be finite and nonnegative."""
        if isinstance(dt, torch.Tensor) and dt.numel() != 1:
            raise ValueError("forcing dt must be scalar.")
        value = as_float(dt)
        if not math.isfinite(value) or value < 0:
            raise ValueError("forcing dt must be finite and nonnegative.")
        return value

    @torch.compiler.disable
    def _innovation(self, batch_size: int, *, step: int) -> torch.Tensor:
        """
        Return the unit solenoidal innovation that advances an accepted step.

        The generator keys the draw by ``(seed, step, batch, stream 1)`` on the host
        (NumPy Philox). It draws ``innovation_block`` steps at a time, so the upload to
        the device is one transfer for each block.

        Args:
            batch_size: The number of samples.
            step: The index of the accepted step.

        Returns:
            The innovation of shape ``(B, modes, D, 2)``.
        """
        cached = self._innovations
        if (
            cached is None
            or cached[1].shape[1] != batch_size
            or not cached[0] <= step < cached[0] + self.innovation_block
        ):
            block = self._projected(
                self._standard_normals(
                    batch_size,
                    steps=range(step, step + self.innovation_block),
                    stream=1,
                )
            )
            cached = self._innovations = (step, block)
        return cached[1][step - cached[0]]

    def _standard_normals(
        self, batch_size: int, *, steps: range, stream: int
    ) -> torch.Tensor:
        shape = (
            len(steps),
            batch_size,
            self.mode_indices.shape[0],
            self.wavevectors.shape[1],
            2,
        )
        values = np.empty(shape, dtype=np.float64)
        for index, step in enumerate(steps):
            for batch in range(batch_size):
                generator = np.random.Generator(
                    np.random.Philox(
                        np.random.SeedSequence([self.config.seed, step, batch, stream])
                    )
                )
                values[index, batch] = generator.standard_normal(shape[2:])
        return torch.as_tensor(
            values,
            dtype=self.wavevectors.dtype,
            device=self.wavevectors.device,
        )

    def _projected(self, values: torch.Tensor) -> torch.Tensor:
        """*values*, shaped ``(..., modes, dimension, 2)``, made perpendicular to k."""
        directions = self.wavevectors / torch.linalg.vector_norm(
            self.wavevectors, dim=1, keepdim=True
        )
        directions = directions[:, :, None]
        return values - (values * directions).sum(dim=-2, keepdim=True) * directions

    def _state_coefficients(
        self,
        state: ForcingState | None,
        *,
        batch_size: int,
        step: int,
        allow_initialize: bool,
    ) -> torch.Tensor:
        if state is None:
            if not allow_initialize:
                raise ValueError(
                    "random_modes state is missing; initialize it with dt=0 "
                    "before advancing or resuming."
                )
            return (
                math.sqrt(self.config.variance)
                * self._projected(
                    self._standard_normals(
                        batch_size, steps=range(step, step + 1), stream=0
                    )
                )[0]
            )
        if state["step"] != step:
            raise ValueError(
                f"random_modes state is for step {state['step']}, not step {step}."
            )
        coefficients = state["coefficients"]
        if coefficients.shape[0] != batch_size:
            raise ValueError("random_modes coefficients do not match the batch size.")
        return coefficients

    def load_checkpoint_state(self, raw: Mapping[str, Any]) -> None:
        """
        Restore the carry, and refuse one that is not the state of this law.

        A carry that fails the checks raises ``ValueError``. The checks cover the keys,
        the settings, the step, the tensor layout and the solenoidal property of the
        coefficients.

        Args:
            raw: The checkpoint mapping. Its ``carry`` entry is the state of this law,
                or it is missing.
        """
        carry = raw.get("carry")
        if carry is not None:
            self._validate_carry(carry)
        super().load_checkpoint_state(raw)

    def _validate_carry(self, state: ForcingState) -> None:
        """What a handed-in carry must be; the law's own transitions keep it so."""
        if not isinstance(state, dict) or set(state) != {
            "coefficients",
            "settings",
            "step",
        }:
            raise ValueError(
                "random_modes state must contain coefficients, settings, and step."
            )
        if state["settings"] != self._settings():
            raise ValueError(
                "random_modes checkpoint settings do not match this forcing term."
            )
        step = state["step"]
        if not isinstance(step, int) or isinstance(step, bool) or step < 0:
            raise ValueError("random_modes state step must be a nonnegative integer.")
        coefficients = state["coefficients"]
        if (
            not isinstance(coefficients, torch.Tensor)
            or coefficients.ndim != 4
            or tuple(coefficients.shape[1:]) != self._coefficient_tail
            or coefficients.dtype != self.wavevectors.dtype
            or coefficients.device != self.wavevectors.device
        ):
            raise ValueError(
                "random_modes coefficients have the wrong shape, dtype, or device."
            )
        if not bool(torch.isfinite(coefficients).all().item()):
            raise ValueError("random_modes coefficients must be finite.")
        directions = self.wavevectors / torch.linalg.vector_norm(
            self.wavevectors, dim=1, keepdim=True
        )
        longitudinal = (
            (coefficients * directions[None, :, :, None]).sum(dim=2).abs().amax()
        )
        tolerance = 512 * self.numeric.eps * coefficients.abs().amax()
        if bool((longitudinal > tolerance).item()):
            raise ValueError("random_modes coefficients must be solenoidal.")

    @property
    def _coefficient_tail(self) -> tuple[int, int, int]:
        return (
            self.mode_indices.shape[0],
            self.context.grid.D,
            2,
        )

    def _settings(self) -> dict[str, int | float | tuple[int, ...] | tuple[float, ...]]:
        """Return checkpoint identity from config and active discretization."""
        geometry = self.context.geometry
        return {
            "seed": self.config.seed,
            "correlation_time": self.config.correlation_time,
            "variance": self.config.variance,
            "maximum_mode": self.config.maximum_mode,
            "global_shape": geometry.global_shape,
            "domain_lengths": geometry.domain_lengths,
        }

    def _state(self, coefficients: torch.Tensor, step: int) -> ForcingState:
        return {
            "coefficients": coefficients,
            "settings": self._settings(),
            "step": step,
        }

    def reconstruct(self, coefficients: torch.Tensor) -> torch.Tensor:
        """
        Reconstruct the uncorrected real acceleration on the local grid.

        The result is ``2 Re sum_m c_m exp(i k_m . x)``. The phase ``k . x`` splits into
        a first-axis part ``a`` and the rest ``b``. Then
        ``Re[c e^{i a} e^{i b}] = (cr cos a - ci sin a) cos b - (cr sin a + ci cos a) sin b``.
        One matrix product therefore gives the sum over modes and over the real and
        imaginary parts. It multiplies a small factor of shape
        ``(batch * dimension * n_0, 2 modes)`` with the plane basis of shape
        ``(2 modes, cells / n_0)``. Here ``n_0`` is the number of local cells along the
        first axis.

        The method keeps the result for the next call with the same coefficient tensor.
        Nothing changes that tensor in place. The half-step velocity of step ``n`` and
        the source of step ``n + 1`` read one state.

        Args:
            coefficients: The Fourier coefficients, of shape ``(B, modes, D, 2)``. The
                last axis holds the real and the imaginary part.

        Returns:
            The acceleration, of shape ``(B, D, *local_shape)``.

        Raises:
            ValueError: If ``coefficients`` has the wrong shape, dtype or device.
        """
        dimension = self.context.grid.D
        if (
            coefficients.ndim != 4
            or tuple(coefficients.shape[1:]) != self._coefficient_tail
            or coefficients.dtype != self.wavevectors.dtype
            or coefficients.device != self.wavevectors.device
        ):
            raise ValueError(
                "random_modes coefficients have the wrong shape, dtype, or device."
            )
        cached = self._reconstruction
        if cached is not None and cached[0] is coefficients:
            return cached[1]
        real = coefficients[..., 0].transpose(1, 2)[:, :, None, :]
        imaginary = coefficients[..., 1].transpose(1, 2)[:, :, None, :]
        cosine, sine = self.first_axis_cos, self.first_axis_sin
        factor = torch.cat(
            (real * cosine - imaginary * sine, real * sine + imaginary * cosine),
            dim=-1,
        )
        field = torch.matmul(
            factor.reshape(-1, factor.shape[-1]), self.plane_basis
        ).reshape(
            coefficients.shape[0],
            dimension,
            *self.context.geometry.local_shape,
        )
        self._reconstruction = (coefficients, field)
        return field

    def _acceleration(
        self, carrier: torch.Tensor, coefficients: torch.Tensor
    ) -> torch.Tensor:
        acceleration = self.reconstruct(coefficients)
        return acceleration - self.carrier_mean(carrier, acceleration)

    def calculate_sources(
        self,
        observables: Mapping[str, torch.Tensor],
        *,
        dt: float | torch.Tensor,
        step: int | torch.Tensor,
        state: ForcingState | None,
    ) -> tuple[dict[str, torch.Tensor], ForcingState]:
        """
        Return the current source and the retry-safe proposed Ornstein-Uhlenbeck state.

        With ``dt = 0`` the law initializes the coefficients when ``state`` is ``None``,
        and returns the source without advancing. With ``dt > 0`` the law needs a state
        of step ``step`` and advances it by the exact finite-time transition. The
        helpers raise ``ValueError`` for a state or an argument that does not fit.

        Args:
            observables: The observables of the state by name. The law reads the momentum
                carrier and ``velocity``.
            dt: The step size, in the active solver time. It must be finite and
                nonnegative.
            step: The index of the accepted step. It must be a nonnegative integer, the
                same for every sample of a batch.
            state: The carry of the previous step, or ``None`` when ``dt = 0``.

        Returns:
            The ``momentum`` source of shape ``(B, D, *spatial)``, and the carry for the
            next step. The carry holds the ``coefficients``, the ``settings`` and the
            ``step``.
        """
        carrier = self.momentum_carrier(observables)
        velocity = observables["velocity"]
        self._validate_layout(carrier, velocity)
        step_number = self._step_as_int(step)
        step_size = self._checked_step_size(dt)
        advancing = step_size > 0
        coefficients = self._state_coefficients(
            state,
            batch_size=velocity.shape[0],
            step=step_number,
            allow_initialize=not advancing,
        )
        force = carrier * self._acceleration(carrier, coefficients)

        if not advancing:
            if state is not None:
                return {"momentum": force}, state
            return {"momentum": force}, self._state(coefficients, step_number)

        decay = math.exp(-step_size / self.config.correlation_time)
        innovation_scale = math.sqrt(
            self.config.variance
            * -math.expm1(-2 * step_size / self.config.correlation_time)
        )
        innovation = self._innovation(velocity.shape[0], step=step_number)
        next_coefficients = decay * coefficients + innovation_scale * innovation
        return {"momentum": force}, self._state(next_coefficients, step_number + 1)


__all__ = ["RandomModesForcingTerm"]
