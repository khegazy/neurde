# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The metric kernels that score a periodic field by its Fourier content.

The kernels are the kinetic energy, the energy of a band of wavenumber shells and the
spectra. The fields are periodic. ``SpectralTerms`` is a separate term family because it
needs ``neurde.utils.spectral``, which the other families never import. Its kernels need
the spatial grid shape, so a mask does not flatten the cells for them.
Their registration sets ``requires_spatial_shape``. Every kernel takes ``pred``,
``target``, ``batch``, ``model`` and ``params``, so that ``Metrics`` calls all of them
the same way.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.nn.functional import relu

from neurde.config.components.metric_terms import (
    EmptyParams,
    ShellBandParams,
    register_metric_term,
)
from neurde.evaluation.metrics.base import MetricFieldDict, TermKernels
from neurde.utils.spectral import fourier_energy_density, shell_spectrum
from neurde.utils.tensor import dtype_eps

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel


class SpectralTerms(TermKernels):
    """The kernels that score a periodic field by its Fourier content."""

    @register_metric_term("relative_kinetic_energy", requires_spatial_shape=True)
    def relative_kinetic_energy(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: MetricFieldDict | None = None,
        model: DistributedNeurdeModel | None = None,
        *,
        params: EmptyParams,
    ) -> torch.Tensor:
        """
        Return the relative squared error of the domain-averaged kinetic energy.

        The inputs are velocity tensors with the components on axis 1. The kinetic
        energy is ``K = 0.5 * <u_i u_i>``, where the brackets are the mean over the
        spatial grid. In 2D, ``K = 0.5 * <u_x^2 + u_y^2>``. In 3D, the same expression
        includes the third component. The loss is::

            <(K_pred - K_target)^2 / (K_target^2 + eps)>

        The loss averages over the remaining sample and time axes. It constrains the
        total kinetic energy but not the scales that carry that energy. The shell-energy
        kernels constrain the scales.

        Args:
            pred: Predicted velocity, shape ``(B, D, *grid)`` or ``(B, D, T, *grid)``.
            target: Target velocity, the same shape as ``pred``.
            batch: The flat inputs of the sample. Unused by this kernel.
            model: The model. Unused by this kernel.
            params: The empty parameters of the term. Unused.

        Returns:
            The mean relative squared error of the kinetic energy, a scalar tensor.
        """
        del params, batch, model
        pred_speed_sq = torch.sum(pred * pred, dim=1)
        target_speed_sq = torch.sum(target * target, dim=1)
        spatial_dims = tuple(
            range(pred_speed_sq.ndim - self.N_spatial_dims, pred_speed_sq.ndim)
        )
        pred_energy = 0.5 * torch.mean(pred_speed_sq, dim=spatial_dims)
        target_energy = 0.5 * torch.mean(target_speed_sq, dim=spatial_dims)
        return torch.mean(
            (pred_energy - target_energy) ** 2
            / (target_energy**2 + dtype_eps(target_energy))
        )

    def _shell_energy_relative_mse(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        min_shell: int = 1,
        max_shell: int | None = None,
        include_zero: bool = False,
    ) -> torch.Tensor:
        """
        Return the relative MSE of the kinetic-energy content inside one Fourier band.

        The compared quantity is the band-integrated shell energy of
        ``_shell_band_energy`` for each sample and time entry::

            (E_pred_band - E_target_band)^2 / (E_target_band^2 + eps)

        Args:
            pred: Prediction, with the components on axis 1.
            target: Target, the same shape as ``pred``.
            min_shell: The first shell of the band.
            max_shell: The last shell of the band. ``None`` takes every shell above
                ``min_shell``.
            include_zero: If true, the band starts at shell 0.

        Returns:
            The mean over the entries, a scalar tensor.
        """
        pred_band = self._shell_band_energy(
            pred,
            min_shell=min_shell,
            max_shell=max_shell,
            include_zero=include_zero,
        )
        target_band = self._shell_band_energy(
            target,
            min_shell=min_shell,
            max_shell=max_shell,
            include_zero=include_zero,
        )
        return torch.mean(
            (pred_band - target_band) ** 2 / (target_band**2 + dtype_eps(target_band))
        )

    def _shell_band_energy(
        self,
        field: torch.Tensor,
        min_shell: int = 1,
        max_shell: int | None = None,
        include_zero: bool = False,
    ) -> torch.Tensor:
        """
        Return the Parseval-normalized energy summed over an integer Fourier band.

        The energy is that of the modes of the shells
        ``min_shell <= shell <= max_shell``
        (:func:`~neurde.utils.spectral.shell_spectrum`). The field has its component axis
        at 1 and its spatial axes at the end, for example ``(B, C, T, Nx, Ny)``. The
        kernel takes the number of spatial axes from ``self.N_spatial_dims``, so it
        works for 2D and 3D. A scalar field such as the 2D vorticity is a field of one
        component.

        Args:
            field: The field, with the components on axis 1 and the spatial axes last.
            min_shell: The first shell of the band.
            max_shell: The last shell of the band. ``None`` takes every shell above
                ``min_shell``.
            include_zero: If true, the band starts at shell 0.

        Returns:
            One value for each sample and time entry.
        """
        spectrum = shell_spectrum(fourier_energy_density(field, self.N_spatial_dims))
        first = 0 if include_zero else min_shell
        last = None if max_shell is None else max_shell + 1
        return spectrum[:, first:last].sum(dim=1)

    def _shell_spectrum(self, field: torch.Tensor) -> torch.Tensor:
        """
        Return the energy of a field in each integer shell ``1 .. min(grid) // 2``.

        Shells past that radius are cut by the corners of the box and are not full
        spheres of modes. The mean, shell 0, is no fluctuation.

        Args:
            field: The field, with the components on axis 1 and the spatial axes last.

        Returns:
            The shell energies, shape ``(N, shells)``.
        """
        density = fourier_energy_density(field, self.N_spatial_dims)
        top = min(density.shape[1:]) // 2
        return shell_spectrum(density)[:, 1 : top + 1]

    @register_metric_term(
        "shell_energy_high_k",
        params=ShellBandParams,
        defaults={"min_shell": 22},
        requires_spatial_shape=True,
    )
    @register_metric_term(
        "shell_energy_mid_k",
        params=ShellBandParams,
        defaults={"min_shell": 12},
        requires_spatial_shape=True,
    )
    @register_metric_term(
        "shell_energy_low_k",
        params=ShellBandParams,
        defaults={"min_shell": 1},
        requires_spatial_shape=True,
    )
    def shell_energy_low_k(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: MetricFieldDict | None = None,
        model: DistributedNeurdeModel | None = None,
        *,
        params: ShellBandParams,
    ) -> torch.Tensor:
        """
        Return the relative energy error in one Fourier band.

        ``params`` gives the shells of the band. The low, the middle and the high band
        terms differ only in the default band (the ``defaults`` of their registration),
        so they are this one kernel.

        Args:
            pred: Prediction of one variable, shape ``(B, C, *grid)`` or
                ``(B, C, T, *grid)``. A mask does not flatten the cells.
            target: Target of the same variable, the same shape as ``pred``.
            batch: The flat inputs of the sample. Unused by this kernel.
            model: The model. Unused by this kernel.
            params: The band: ``min_shell``, ``max_shell`` and ``include_zero``.

        Returns:
            The mean relative squared error of the band energy, a scalar tensor.
        """
        return self._shell_energy_relative_mse(
            pred,
            target,
            min_shell=params.min_shell,
            max_shell=params.max_shell,
            include_zero=params.include_zero,
        )

    @register_metric_term(
        "shell_energy_high_k_excess",
        params=ShellBandParams,
        defaults={"min_shell": 24},
        requires_spatial_shape=True,
    )
    def shell_energy_high_k_excess(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: MetricFieldDict | None = None,
        model: DistributedNeurdeModel | None = None,
        *,
        params: ShellBandParams,
    ) -> torch.Tensor:
        """
        Return a one-sided penalty on the high-wavenumber energy.

        The kernel compares the predicted and the target energy in a high-k band::

            <relu(log((E_pred_band + eps) / (E_target_band + eps)))^2>

        If the prediction has less high-k energy than the target, the term is zero. It
        is therefore an artifact guard. It suppresses excess grid-scale energy without
        forcing an exact match of a noisy high-k tail. A config can apply it to the
        velocity and to the vorticity with ``variable_scales`` to make the vorticity
        guard stronger.

        Args:
            pred: Prediction of one variable, shape ``(B, C, *grid)`` or
                ``(B, C, T, *grid)``. A mask does not flatten the cells.
            target: Target of the same variable, the same shape as ``pred``.
            batch: The flat inputs of the sample. Unused by this kernel.
            model: The model. Unused by this kernel.
            params: The band: ``min_shell``, ``max_shell`` and ``include_zero``.

        Returns:
            The mean squared excess of the log energy ratio, a scalar tensor.
        """
        pred_band = self._shell_band_energy(
            pred,
            min_shell=params.min_shell,
            max_shell=params.max_shell,
            include_zero=params.include_zero,
        )
        target_band = self._shell_band_energy(
            target,
            min_shell=params.min_shell,
            max_shell=params.max_shell,
            include_zero=params.include_zero,
        )
        eps = dtype_eps(target_band)
        ratio = (pred_band + eps) / (target_band + eps)
        return torch.mean(relu(torch.log(ratio)) ** 2)

    @register_metric_term("spectral_error", requires_spatial_shape=True)
    def spectral_error(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: MetricFieldDict | None = None,
        model: DistributedNeurdeModel | None = None,
        *,
        params: EmptyParams,
    ) -> torch.Tensor:
        """
        Return the log-magnitude spectral error, mode by mode.

        The error is ``mean_k (log(|F pred(k)| + eps) - log(|F target(k)| + eps))^2``.
        Here ``F`` is the orthonormal FFT over the spatial axes.

        Every mode weighs the same. The kernel therefore compares one realization with
        another and not their spectra, which ``relative_spectral_error`` compares. A
        field and the same field translated have the same mode magnitudes and score
        zero. A spectral loss gives a small-scale mode, whose energy is small, the
        weight of a large-scale mode. The L1 and L2 norms leave that weight to the large
        scales. The magnitude is the modulus of a complex number. Its gradient is 0, not
        NaN, at a mode that is exactly 0. A constant field and a mode that the grid
        cannot hold have such modes.

        Args:
            pred: Prediction of one variable, shape ``(B, C, *grid)`` or
                ``(B, C, T, *grid)``. A mask does not flatten the cells.
            target: Target of the same variable, the same shape as ``pred``.
            batch: The flat inputs of the sample. Unused by this kernel.
            model: The model. Unused by this kernel.
            params: The empty parameters of the term. Unused.

        Returns:
            The mean squared difference of the log magnitudes, a scalar tensor.
        """
        del params, batch, model
        axes = tuple(range(-self.N_spatial_dims, 0))
        pred_magnitude = torch.fft.fftn(pred, dim=axes, norm="ortho").abs()
        target_magnitude = torch.fft.fftn(target, dim=axes, norm="ortho").abs()
        eps = dtype_eps(pred)
        return torch.mean(
            (torch.log(pred_magnitude + eps) - torch.log(target_magnitude + eps)) ** 2
        )

    @register_metric_term("relative_spectral_error", requires_spatial_shape=True)
    def relative_spectral_error(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: MetricFieldDict | None = None,
        model: DistributedNeurdeModel | None = None,
        *,
        params: EmptyParams,
    ) -> torch.Tensor:
        """
        Return the mean squared log-ratio of the shell-binned energy spectra.

        The error is ``mean_k (log(E_pred(k) + eps) - log(E_target(k) + eps))^2``, the
        mean over the shells. Here ``E(k)`` is the energy of the field in the integer
        wavenumber shell ``k`` (``1 .. N/2``, ``_shell_spectrum``).

        Every scale weighs the same whatever its energy. The kernel compares the
        spectrum, a statistic of the flow, and not the Fourier coefficients of one
        realization. A translated field scores zero. So does a field whose wave vectors
        are rotated within their shells. ``spectral_error`` compares the magnitude of
        each mode, and this kernel compares the energy of each shell. A flow with the
        right spectrum and the wrong phases has no error here. A prediction that is a
        multiple ``a`` of the target scores ``(2 log a)^2``.

        Args:
            pred: Prediction of one variable, shape ``(B, C, *grid)`` or
                ``(B, C, T, *grid)``. A mask does not flatten the cells.
            target: Target of the same variable, the same shape as ``pred``.
            batch: The flat inputs of the sample. Unused by this kernel.
            model: The model. Unused by this kernel.
            params: The empty parameters of the term. Unused.

        Returns:
            The mean squared log-ratio of the shell energies, a scalar tensor.
        """
        del params, batch, model

        pred_spectrum = self._shell_spectrum(pred)
        target_spectrum = self._shell_spectrum(target)
        eps = dtype_eps(pred)
        return torch.mean(
            (torch.log(pred_spectrum + eps) - torch.log(target_spectrum + eps)).square()
        )
