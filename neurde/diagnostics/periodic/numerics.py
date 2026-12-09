# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Spectra, structure functions and snapshot statistics of a periodic flow field.

The analysis files and ``neurde.diagnostics.diagnostics`` call these functions on tensors
and arrays. The file holds only numerics. It has no rollout reader, no config and no
figure code, so a solver, a saved rollout or a test can call it. The conventions and the
references of the formulas are in :mod:`neurde.diagnostics.periodic`.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable

import numpy as np
import torch

from neurde.utils.derivatives import derivative, divergence, vorticity
from neurde.utils.layout import SPATIAL_AXIS_NAMES
from neurde.utils.spectral import (
    axis_spacings,
    fourier_energy_density,
    largest_shell,
    shell_spectrum,
    spectral_derivative,
)
from neurde.utils.tensor import dtype_eps

type FieldArray = torch.Tensor | np.ndarray
"""A recorded field: a tensor off a live carrier, or an array off disk."""


def _as_tensor(field: FieldArray) -> torch.Tensor:
    """Return ``field`` as a float64 tensor on its own device (CPU for an array)."""
    return torch.as_tensor(field).detach().to(torch.float64)


def velocity_tensor(velocity: FieldArray) -> torch.Tensor:
    """
    Normalize a velocity field to shape ``(D, *grid)``.

    The input is one saved velocity field. The function converts it to a float64 tensor
    on the device of the input.

    Args:
        velocity: Velocity, shape ``(D, *grid)`` or ``(1, D, *grid)``, with D 2 or 3.

    Returns:
        The velocity as a float64 tensor of shape ``(D, *grid)``.

    Raises:
        ValueError: If D is not 2 or 3, or if the field has a time axis.
    """
    velocity_t = _as_tensor(velocity)
    if velocity_t.ndim >= 4 and velocity_t.shape[0] == 1:
        velocity_t = velocity_t[0]
    if velocity_t.ndim < 3 or velocity_t.shape[0] not in (2, 3):
        raise ValueError(
            "velocity must have shape (D, *grid) or (1, D, *grid); "
            f"got {tuple(velocity_t.shape)}"
        )
    dim = velocity_t.shape[0]
    if velocity_t.ndim != dim + 1:
        raise ValueError(
            "velocity must contain one field with no time axis; expected "
            f"({dim}, *grid) with {dim} spatial axes, got {tuple(velocity_t.shape)}"
        )
    return velocity_t


def _scalar_field_tensor(field: FieldArray) -> torch.Tensor:
    """Normalize scalar fields to shape (*grid)."""
    field_t = _as_tensor(field)
    while field_t.ndim >= 3 and field_t.shape[0] == 1:
        field_t = field_t[0]
    return field_t


def _shell_energies(
    density: torch.Tensor, include_zero: bool, max_shell: int | None
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the shell numbers and the shell energies of one field.

    Args:
        density: Fourier energy density of the field, shape ``(1, *grid)``.
        include_zero: If true, start at shell 0. Otherwise start at shell 1.
        max_shell: The last shell. ``None`` takes the largest shell on the grid.

    Returns:
        The shell numbers as int64 and the energy of each shell.
    """
    top = largest_shell(tuple(density.shape[1:])) if max_shell is None else max_shell
    start = 0 if include_zero else 1
    spectrum = shell_spectrum(density, minlength=top + 1)[0]
    return (
        np.arange(start, top + 1, dtype=np.int64),
        spectrum[start : top + 1].cpu().numpy(),
    )


def _isotropic_wavenumber_spacing(
    grid_shape: Iterable[int],
    spacing: float | Iterable[float],
    *,
    context: str,
) -> float:
    """Return ``2 pi / L`` of an isotropic periodic domain, else raise ValueError."""
    shape = tuple(grid_shape)
    spacing_values = axis_spacings(shape, spacing)
    lengths = [n * dx for n, dx in zip(shape, spacing_values)]
    domain_length = float(np.mean(lengths))
    if not np.allclose(lengths, domain_length):
        raise ValueError(
            f"{context} assumes an isotropic periodic domain; "
            f"got side lengths {lengths}"
        )
    return 2.0 * math.pi / domain_length


def shell_energy_spectrum(
    velocity: FieldArray,
    *,
    include_zero: bool = False,
    max_shell: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the integer-shell kinetic-energy spectrum.

    For a velocity ``u_i`` on a periodic grid, the function computes the shell energy::

        E_n = sum_{round(|m|)=n} 0.5 * |u_hat_i(m)|^2 / V^2

    Here ``V = prod(grid_shape)``, and the FFT is unnormalized. With the zero mode
    included, the shell energies sum to the kinetic energy::

        sum_n E_n = K = 0.5 * <u_i u_i>

    ``E_n`` is a shell-integrated energy and not yet a continuum density. On a cubic or
    isotropic domain of side length ``L``, the continuum spectrum is approximately::

        E(kappa_n) ~= E_n / Delta kappa,  kappa_n = n * 2 pi / L

    Here ``Delta kappa = 2 pi / L``, so that ``K = int E(kappa) d kappa``. Turbulence
    texts such as [@Pope2000; @Frisch1995] use this spectrum convention.

    Args:
        velocity: Velocity, shape ``(D, *grid)`` or ``(1, D, *grid)``, with D 2 or 3.
        include_zero: If true, include the ``k = 0`` shell. The initial fields of a
            periodic flow have a zero mean velocity, so this shell holds negligible
            energy there.
        max_shell: The largest shell to include. ``None`` takes the largest integer
            shell on the FFT grid.

    Returns:
        A tuple ``(shells, E_k)``. ``shells`` holds the integer shell numbers. ``E_k``
        is the kinetic energy summed over each shell. With ``include_zero`` false,
        ``sum(E_k)`` equals the kinetic energy minus the energy of the mean flow.

    References:
        - [@Pope2000]
        - [@Frisch1995]
    """
    velocity_t = velocity_tensor(velocity)
    density = fourier_energy_density(velocity_t[None], velocity_t.ndim - 1)
    return _shell_energies(density, include_zero, max_shell)


def shell_enstrophy_spectrum(
    velocity: FieldArray,
    *,
    spacing: float | Iterable[float] = 1.0,
    include_zero: bool = False,
    max_shell: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the integer-shell enstrophy spectrum of a 2D velocity field.

    The 2D scalar vorticity is::

        omega = d_x u_y - d_y u_x

    The shell enstrophy is::

        Z_n = sum_{round(|m|)=n} 0.5 * |omega_hat(m)|^2 / V^2,
        sum_n Z_n = Omega = 0.5 * <omega^2>

    In incompressible 2D turbulence, the continuum enstrophy spectrum obeys
    ``Z(k) = k^2 E(k)``. A direct-enstrophy energy spectrum ``E(k) ~ k^(-3)`` therefore
    gives ``Z(k) ~ k^(-1)``. Enstrophy is the second inviscid quadratic invariant in the
    Kraichnan--Batchelor 2D dual-cascade theory [@Kraichnan1967].

    Args:
        velocity: Velocity, shape ``(2, *grid)`` or ``(1, 2, *grid)``.
        spacing: Grid spacing of the vorticity derivatives. One value for every axis or
            one value for each axis. Default 1.0 (lattice units).
        include_zero: If true, include the ``k = 0`` shell.
        max_shell: The largest shell to include. ``None`` takes the largest integer
            shell on the FFT grid.

    Returns:
        A tuple ``(shells, Z_n)`` of the integer shell numbers and the enstrophy summed
        over each shell.

    Raises:
        ValueError: If the velocity is not 2D.

    References:
        - [@Kraichnan1967]
        - [@Boffetta2012]
    """
    velocity_t = velocity_tensor(velocity)
    if velocity_t.shape[0] != 2:
        raise ValueError("shell_enstrophy_spectrum is defined for 2D velocity fields")
    vort = vorticity(velocity_t, spacing=spacing)
    density = fourier_energy_density(vort[None, None], 2)
    return _shell_energies(density, include_zero, max_shell)


def kolmogorov_normalized_spectrum(
    shells: np.ndarray,
    shell_energy: np.ndarray,
    grid_shape: Iterable[int],
    viscosity: float,
    dissipation_rate: float,
    *,
    spacing: float | Iterable[float] = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Normalize the spectrum in Kolmogorov units.

    For kinematic viscosity ``nu`` and dissipation rate ``epsilon``, the Kolmogorov
    length and velocity scales are::

        eta_K = (nu^3 / epsilon)^(1/4),
        u_eta = (nu epsilon)^(1/4)

    The returned axes are ``kappa eta_K`` and ``E(kappa) / (eta_K u_eta^2)``.
    ``shell_energy`` is the discrete energy of each integer shell. The function converts
    it to an approximate continuum spectrum with ``Delta kappa = 2 pi / L``. Standard
    turbulence texts and the entropic MRT LBM study [@Dorschner2016] use this normalization. A
    domain that is not isotropic raises ``ValueError`` in the helper that finds ``L``.

    Args:
        shells: Integer shell numbers ``n``, from ``shell_energy_spectrum``.
        shell_energy: Energy of each shell, the same length as ``shells``.
        grid_shape: The sizes of the spatial axes.
        viscosity: Kinematic viscosity ``nu``. Must be positive.
        dissipation_rate: Kinetic-energy dissipation rate ``epsilon``. Must be positive.
        spacing: Grid spacing. One value for every axis or one value for each axis.
            Default 1.0 (lattice units).

    Returns:
        A tuple of the wavenumbers ``kappa eta_K`` and the spectrum
        ``E(kappa) / (eta_K u_eta^2)``, one entry for each shell.

    Raises:
        ValueError: If ``viscosity`` or ``dissipation_rate`` is not positive.

    References:
        - [@Pope2000]
        - [@Dorschner2016]
    """
    shells_np = np.asarray(shells, dtype=np.float64)
    energy_np = np.asarray(shell_energy, dtype=np.float64)
    shape = tuple(grid_shape)
    delta_kappa = _isotropic_wavenumber_spacing(
        shape,
        spacing,
        context="Kolmogorov spectrum normalization",
    )

    nu = viscosity
    epsilon = dissipation_rate
    if nu <= 0.0 or epsilon <= 0.0:
        raise ValueError("viscosity and dissipation_rate must be positive")

    eta = (nu**3 / epsilon) ** 0.25
    u_eta = (nu * epsilon) ** 0.25
    kappa = shells_np * delta_kappa
    e_kappa = energy_np / delta_kappa
    return kappa * eta, e_kappa / (eta * u_eta**2)


def two_dimensional_cascade_spectra(
    velocity: FieldArray,
    *,
    spacing: float | Iterable[float] = 1.0,
    energy_transfer_rate: float | None = None,
    enstrophy_transfer_rate: float | None = None,
    include_zero: bool = False,
    max_shell: int | None = None,
) -> dict[str, np.ndarray]:
    """
    Return the 2D energy and enstrophy spectra and the optional compensated spectra.

    In 2D incompressible turbulence, the kinetic energy ``K`` and the enstrophy
    ``Omega`` are both inviscid quadratic invariants. The dual-cascade theory predicts::

        inverse energy cascade:     E(k) = C_e epsilon^(2/3) k^(-5/3),
        direct enstrophy cascade:   E(k) = C_b beta^(2/3) k^(-3)

    Here ``epsilon`` is the upscale energy-transfer rate, ``beta`` is the downscale
    enstrophy-transfer rate, and ``C_e`` and ``C_b`` are constants. The compensated
    spectra are therefore ``E(k) k^(5/3) / epsilon^(2/3)`` and
    ``E(k) k^3 / beta^(2/3)``. The function accepts only 2D hydrodynamic fields. The 3D
    enstrophy dynamics and the MHD cascades are different physical problems. A domain
    that is not isotropic raises ``ValueError`` in the helper that finds ``L``.

    Args:
        velocity: Velocity, shape ``(2, *grid)`` or ``(1, 2, *grid)``.
        spacing: Grid spacing. One value for every axis or one value for each axis.
            Default 1.0 (lattice units).
        energy_transfer_rate: Upscale energy-transfer rate ``epsilon``. Must be
            positive. ``None`` leaves out the compensated inverse-cascade spectrum.
        enstrophy_transfer_rate: Downscale enstrophy-transfer rate ``beta``. Must be
            positive. ``None`` leaves out the compensated direct-cascade spectrum.
        include_zero: If true, include the ``k = 0`` shell.
        max_shell: The largest shell to include. ``None`` takes the largest integer
            shell on the FFT grid.

    Returns:
        A dict of float64 arrays, one entry for each shell: ``shell``, ``wavenumber``,
        ``shell_energy``, ``energy_spectrum``, ``shell_enstrophy`` and
        ``enstrophy_spectrum``. The spectra are the shell values divided by
        ``Delta kappa = 2 pi / L``. The key ``inverse_energy_cascade_compensated``
        follows when ``energy_transfer_rate`` is set, and
        ``direct_enstrophy_cascade_compensated`` when ``enstrophy_transfer_rate`` is
        set. Both are NaN at wavenumber 0.

    Raises:
        ValueError: If the velocity is not 2D, or if a transfer rate is not positive.

    References:
        - [@Kraichnan1967]
        - [@Boffetta2012]
    """
    velocity_t = velocity_tensor(velocity)
    if velocity_t.shape[0] != 2:
        raise ValueError("two_dimensional_cascade_spectra requires a 2D velocity field")

    grid_shape = tuple(velocity_t.shape[1:])
    delta_kappa = _isotropic_wavenumber_spacing(
        grid_shape,
        spacing,
        context="Two-dimensional cascade spectra",
    )
    shells, shell_energy = shell_energy_spectrum(
        velocity_t,
        include_zero=include_zero,
        max_shell=max_shell,
    )
    _, shell_enstrophy = shell_enstrophy_spectrum(
        velocity_t,
        spacing=spacing,
        include_zero=include_zero,
        max_shell=max_shell,
    )

    shells_float = shells.astype(np.float64)
    wavenumber = shells_float * delta_kappa
    energy_spectrum = shell_energy / delta_kappa
    enstrophy_spectrum = shell_enstrophy / delta_kappa
    result = {
        "shell": shells_float,
        "wavenumber": wavenumber,
        "shell_energy": shell_energy,
        "energy_spectrum": energy_spectrum,
        "shell_enstrophy": shell_enstrophy,
        "enstrophy_spectrum": enstrophy_spectrum,
    }

    if energy_transfer_rate is not None:
        epsilon = energy_transfer_rate
        if epsilon <= 0.0:
            raise ValueError("energy_transfer_rate must be positive")
        compensated = np.full_like(energy_spectrum, np.nan)
        mask = wavenumber > 0.0
        compensated[mask] = (
            energy_spectrum[mask]
            * wavenumber[mask] ** (5.0 / 3.0)
            / epsilon ** (2.0 / 3.0)
        )
        result["inverse_energy_cascade_compensated"] = compensated

    if enstrophy_transfer_rate is not None:
        eta = enstrophy_transfer_rate
        if eta <= 0.0:
            raise ValueError("enstrophy_transfer_rate must be positive")
        compensated = np.full_like(energy_spectrum, np.nan)
        mask = wavenumber > 0.0
        compensated[mask] = (
            energy_spectrum[mask] * wavenumber[mask] ** 3.0 / eta ** (2.0 / 3.0)
        )
        result["direct_enstrophy_cascade_compensated"] = compensated

    return result


def flow_energy_spectra(
    velocity: FieldArray,
    *,
    magnetic_field: FieldArray | None = None,
    spacing: float | Iterable[float] = 1.0,
    energy_transfer_rate: float | None = None,
    include_zero: bool = False,
    max_shell: int | None = None,
) -> dict[str, np.ndarray]:
    """
    Return the physical-wavenumber energy spectra of a hydrodynamic or MHD field.

    For a hydrodynamic field, ``energy_spectrum`` is the kinetic-energy spectrum. With a
    magnetic field, it is the total MHD energy spectrum, the sum of the kinetic and the
    magnetic spectra. The magnetic field uses the Neurde MHD convention with ``mu_0``
    absorbed, so the magnetic energy is ``0.5 * <B_i B_i>``. This agrees with the
    lattice-kinetic MHD convention [@Dellar2002] that the MHD solver uses.

    For 3D hydrodynamic homogeneous isotropic turbulence (HIT), the optional compensated
    spectrum has the usual Kolmogorov form ``E(k) k^(5/3) / epsilon^(2/3)``. A domain
    that is not isotropic raises ``ValueError`` in the helper that finds ``L``.

    Args:
        velocity: Velocity, shape ``(D, *grid)`` or ``(1, D, *grid)``, with D 2 or 3.
        magnetic_field: Magnetic field on the grid of ``velocity``, in the same layout.
            ``None`` selects a hydrodynamic field.
        spacing: Grid spacing. One value for every axis or one value for each axis.
            Default 1.0 (lattice units).
        energy_transfer_rate: Energy transfer rate ``epsilon``. Must be positive.
            ``None`` leaves out the compensated spectrum.
        include_zero: If true, include the ``k = 0`` shell.
        max_shell: The largest shell to include. ``None`` takes the largest integer
            shell on the FFT grid.

    Returns:
        A dict of float64 arrays, one entry for each shell: ``shell``, ``wavenumber``,
        ``shell_kinetic_energy``, ``kinetic_energy_spectrum``, ``shell_energy`` and
        ``energy_spectrum``. With a magnetic field, ``shell_magnetic_energy`` and
        ``magnetic_energy_spectrum`` follow. With ``energy_transfer_rate``,
        ``kolmogorov_compensated_energy_spectrum`` follows, NaN at wavenumber 0.

    Raises:
        ValueError: If ``energy_transfer_rate`` is not positive, or if the grid of
            ``magnetic_field`` differs from that of ``velocity``.
        RuntimeError: If the magnetic and the kinetic shell grids differ.

    References:
        - [@Pope2000]
        - [@Frisch1995]
        - [@Dellar2002]
    """
    velocity_t = velocity_tensor(velocity)
    grid_shape = tuple(velocity_t.shape[1:])
    delta_kappa = _isotropic_wavenumber_spacing(
        grid_shape,
        spacing,
        context="Energy spectra",
    )
    shells, shell_kinetic = shell_energy_spectrum(
        velocity_t,
        include_zero=include_zero,
        max_shell=max_shell,
    )

    shells_float = shells.astype(np.float64)
    wavenumber = shells_float * delta_kappa
    kinetic_spectrum = shell_kinetic / delta_kappa
    shell_total = shell_kinetic.copy()
    result = {
        "shell": shells_float,
        "wavenumber": wavenumber,
        "shell_kinetic_energy": shell_kinetic,
        "kinetic_energy_spectrum": kinetic_spectrum,
    }

    if magnetic_field is not None:
        magnetic_t = velocity_tensor(magnetic_field)
        if tuple(magnetic_t.shape[1:]) != grid_shape:
            raise ValueError(
                "magnetic_field grid shape must match velocity grid shape; "
                f"got {magnetic_t.shape[1:]} and {grid_shape}"
            )
        magnetic_shells, shell_magnetic = shell_energy_spectrum(
            magnetic_t,
            include_zero=include_zero,
            max_shell=max_shell,
        )
        if not np.array_equal(magnetic_shells, shells):
            raise RuntimeError("magnetic and kinetic shell grids do not match")
        shell_total = shell_total + shell_magnetic
        result.update(
            {
                "shell_magnetic_energy": shell_magnetic,
                "magnetic_energy_spectrum": shell_magnetic / delta_kappa,
            }
        )

    energy_spectrum = shell_total / delta_kappa
    result.update(
        {
            "shell_energy": shell_total,
            "energy_spectrum": energy_spectrum,
        }
    )

    if energy_transfer_rate is not None:
        epsilon = energy_transfer_rate
        if epsilon <= 0.0:
            raise ValueError("energy_transfer_rate must be positive")
        compensated = np.full_like(energy_spectrum, np.nan)
        mask = wavenumber > 0.0
        compensated[mask] = (
            energy_spectrum[mask]
            * wavenumber[mask] ** (5.0 / 3.0)
            / epsilon ** (2.0 / 3.0)
        )
        result["kolmogorov_compensated_energy_spectrum"] = compensated

    return result


def infer_spectrum_family(
    velocity_dimension: int,
    *,
    has_magnetic_field: bool = False,
) -> str:
    """
    Select the inertial-range spectrum family from the available fields.

    A magnetic field takes precedence over the hydrodynamic 2D and 3D choice. A 2D MHD
    flow does not suit the 2D hydrodynamic dual-cascade plot. Hydrodynamic D=2 selects
    the Kraichnan--Batchelor dual-cascade diagnostics. Hydrodynamic D=3 selects the
    standard HIT energy-spectrum diagnostics.

    Args:
        velocity_dimension: The number D of velocity components.
        has_magnetic_field: If true, the rollout holds a magnetic field.

    Returns:
        ``mhd_energy`` with a magnetic field. Otherwise ``two_dimensional_cascade`` for
        D=2 and ``three_dimensional_energy`` for D=3.

    Raises:
        ValueError: If there is no magnetic field and D is neither 2 nor 3.
    """
    dim = velocity_dimension
    if has_magnetic_field:
        return "mhd_energy"
    if dim == 2:
        return "two_dimensional_cascade"
    if dim == 3:
        return "three_dimensional_energy"
    raise ValueError(f"unsupported velocity dimension D={dim}")


def longitudinal_structure_functions(
    velocity: FieldArray,
    *,
    separations: Iterable[int] | None = None,
    orders: Iterable[int] = (2, 4),
    directions: Iterable[int] | None = None,
) -> dict[str, np.ndarray]:
    """
    Compute longitudinal structure functions.

    For each coordinate-axis separation ``r``, the longitudinal increment is::

        delta_r u = (u(x + r e_i) - u(x)) . e_i

    The returned moments are::

        S_p(r) = <(delta_r u)^p>

    Each moment is averaged over space and over the selected coordinate directions. It
    is an axis-aligned version of the longitudinal inertial-range statistic of
    turbulence texts and of the entropic LBM study [@Buzzicotti2021].

    Args:
        velocity: Velocity, shape ``(D, *grid)`` or ``(1, D, *grid)``, with D 2 or 3.
        separations: Positive integer shifts, in cells. ``None`` takes ``1`` to
            ``max(1, min(grid) // 4)``.
        orders: The orders ``p`` of the moments.
        directions: The velocity components, and axes, to average over. ``None`` takes
            all.

    Returns:
        A dict of float64 arrays. ``separation`` holds the shifts and ``S<p>`` the
        moment of each order. ``structure_kurtosis`` is ``S4 / S2^2``, NaN where
        ``|S2|`` is at roundoff, and appears when the orders include 2 and 4.

    Raises:
        ValueError: If a direction is outside the velocity dimension, or if a separation
            is not positive.

    References:
        - [@Pope2000]
        - [@Buzzicotti2021]
    """
    velocity_t = velocity_tensor(velocity)
    dim, *grid_shape = velocity_t.shape
    grid_shape = tuple(grid_shape)
    if directions is None:
        direction_values = tuple(range(dim))
    else:
        direction_values = tuple(directions)
    for axis in direction_values:
        if axis < 0 or axis >= dim:
            raise ValueError(f"direction {axis} outside velocity dimension {dim}")

    if separations is None:
        max_separation = max(1, min(grid_shape) // 4)
        separation_values = np.arange(1, max_separation + 1, dtype=np.int64)
    else:
        separation_values = np.asarray(list(separations), dtype=np.int64)
        if np.any(separation_values <= 0):
            raise ValueError("separations must be positive integer shifts")

    order_values = tuple(orders)
    result: dict[str, np.ndarray] = {"separation": separation_values.astype(np.float64)}

    for order in order_values:
        values = np.empty_like(separation_values, dtype=np.float64)
        for i, separation in enumerate(separation_values):
            moments = torch.stack(
                [
                    (
                        torch.roll(velocity_t[axis], shifts=-int(separation), dims=axis)
                        - velocity_t[axis]
                    )
                    .pow(order)
                    .mean()
                    for axis in direction_values
                ]
            )
            values[i] = moments.mean().item()
        result[f"S{order}"] = values

    if "S2" in result and "S4" in result:
        result["structure_kurtosis"] = np.divide(
            result["S4"],
            result["S2"] ** 2,
            out=np.full_like(result["S2"], np.nan),
            where=np.abs(result["S2"]) > dtype_eps(result["S2"]),
        )
    return result


def local_structure_exponents(
    structure_functions: dict[str, np.ndarray],
    *,
    orders: Iterable[int] = (2, 4),
) -> dict[str, np.ndarray]:
    """
    Compute the local scaling exponents ``xi_p(r) = d log(S_p) / d log(r)``.

    When ``S2`` and ``S4`` are available, ``ess_xi4_over_xi2`` is the local ESS
    exponent::

        d log(S4) / d log(S2) = xi_4(r) / xi_2(r)

    ESS is extended self-similarity. It plots one structure function against another
    when the inertial interval is short.

    Args:
        structure_functions: The result of ``longitudinal_structure_functions``, with
            ``separation`` and the ``S<p>`` arrays.
        orders: The orders ``p`` to compute. An order without an ``S<p>`` array is
            skipped.

    Returns:
        A dict of float64 arrays. ``xi<p>`` holds the exponent of each order, NaN where
        ``S<p>`` is not positive, and all NaN with fewer than two positive values.
        ``ess_xi4_over_xi2`` follows when ``xi2`` and ``xi4`` are present.

    References:
        - [@Benzi1993]
    """
    separations = np.asarray(structure_functions["separation"], dtype=np.float64)
    log_r = np.log(separations)
    result: dict[str, np.ndarray] = {}
    for order in orders:
        key = f"S{order}"
        if key not in structure_functions:
            continue
        values = np.asarray(structure_functions[key], dtype=np.float64)
        xi = np.full_like(values, np.nan)
        mask = values > 0.0
        if np.count_nonzero(mask) >= 2:
            xi[mask] = np.gradient(np.log(values[mask]), log_r[mask])
        result[f"xi{order}"] = xi
    if "xi2" in result and "xi4" in result:
        result["ess_xi4_over_xi2"] = np.divide(
            result["xi4"],
            result["xi2"],
            out=np.full_like(result["xi4"], np.nan),
            where=np.abs(result["xi2"]) > dtype_eps(result["xi2"]),
        )
    return result


def inertial_range_statistics(
    velocity: FieldArray,
    *,
    separations: Iterable[int] | None = None,
    orders: Iterable[int] = (2, 4),
    directions: Iterable[int] | None = None,
) -> dict[str, np.ndarray]:
    """
    Compute the structure functions and their local scaling statistics.

    The result bundles ``S_p(r)``, the local exponents ``xi_p(r)`` and the ESS ratio
    ``xi_4/xi_2``. They are diagnostics of periodic homogeneous turbulence.

    Args:
        velocity: Velocity, shape ``(D, *grid)`` or ``(1, D, *grid)``, with D 2 or 3.
        separations: Positive integer shifts, in cells. ``None`` takes ``1`` to
            ``max(1, min(grid) // 4)``.
        orders: The orders ``p`` of the moments.
        directions: The velocity components, and axes, to average over. ``None`` takes
            all.

    Returns:
        The arrays of ``longitudinal_structure_functions`` and of
        ``local_structure_exponents``, in one dict.
    """
    stats = longitudinal_structure_functions(
        velocity, separations=separations, orders=orders, directions=directions
    )
    stats.update(local_structure_exponents(stats, orders=orders))
    return stats


def two_point_correlation(
    velocity: FieldArray,
    *,
    separations: Iterable[int] | None = None,
    directions: Iterable[int] | None = None,
    normalize: bool = True,
) -> dict[str, np.ndarray]:
    """
    Compute axis-aligned two-point velocity correlations.

    The correlation uses the fluctuating velocity ``u'``, the velocity minus its mean::

        R_uu(r) = <u_i'(x) u_i'(x + r e_j)>

    The average runs over space, over the velocity component ``i`` and over the selected
    coordinate directions ``j``. A normalized correlation divides ``R_uu(r)`` by
    ``R_uu(0)``. Two-point correlations are standard diagnostics of homogeneous
    turbulence. The function infers D from the shape of the velocity.

    Args:
        velocity: Velocity, shape ``(D, *grid)`` or ``(1, D, *grid)``, with D 2 or 3.
        separations: Non-negative integer shifts, in cells. ``None`` takes ``0`` to
            ``max(1, min(grid) // 4)``.
        directions: The coordinate axes to average over. ``None`` takes all.
        normalize: If true, add the correlation divided by ``R_uu(0)``.

    Returns:
        A dict of float64 arrays. ``separation`` holds the shifts and
        ``two_point_correlation`` holds ``R_uu``. With ``normalize``,
        ``normalized_two_point_correlation`` follows, NaN where ``|R_uu(0)|`` is at
        roundoff.

    Raises:
        ValueError: If a direction is outside the velocity dimension, or if a separation
            is negative.

    References:
        - [@Pope2000]
        - [@Davidson2015]
    """
    velocity_t = velocity_tensor(velocity)
    dim, *grid_shape = velocity_t.shape
    grid_shape = tuple(grid_shape)
    fluctuations = velocity_t - velocity_t.mean(
        dim=tuple(range(1, velocity_t.ndim)), keepdim=True
    )

    if directions is None:
        direction_values = tuple(range(dim))
    else:
        direction_values = tuple(directions)
    for axis in direction_values:
        if axis < 0 or axis >= dim:
            raise ValueError(f"direction {axis} outside velocity dimension {dim}")

    if separations is None:
        max_separation = max(1, min(grid_shape) // 4)
        separation_values = np.arange(0, max_separation + 1, dtype=np.int64)
    else:
        separation_values = np.asarray(list(separations), dtype=np.int64)
        if np.any(separation_values < 0):
            raise ValueError("separations must be non-negative integer shifts")

    values = np.empty_like(separation_values, dtype=np.float64)
    for i, separation in enumerate(separation_values):
        moments = torch.stack(
            [
                (
                    fluctuations
                    * torch.roll(fluctuations, shifts=-int(separation), dims=axis + 1)
                )
                .sum(dim=0)
                .mean()
                for axis in direction_values
            ]
        )
        values[i] = moments.mean().item()

    result = {
        "separation": separation_values.astype(np.float64),
        "two_point_correlation": values,
    }
    if normalize:
        zero = (
            values[0]
            if len(values) > 0 and separation_values[0] == 0
            else (fluctuations * fluctuations).sum(dim=0).mean().item()
        )
        result["normalized_two_point_correlation"] = np.divide(
            values,
            zero,
            out=np.full_like(values, np.nan),
            where=abs(zero) > dtype_eps(values),
        )
    return result


def kinetic_energy(velocity: FieldArray) -> float:
    """
    Return the kinetic energy per unit mass, ``K = 0.5 * <u_i u_i>``.

    This is the constant-density turbulence convention that the shell spectrum and the
    periodic-flow diagnostics use. A variable-density flow needs a density-weighted
    energy. This function does not use one.

    Args:
        velocity: Velocity, shape ``(D, *grid)`` or ``(1, D, *grid)``, with D 2 or 3.

    Returns:
        The spatial mean of ``0.5 * u_i u_i``.
    """
    velocity_t = velocity_tensor(velocity)
    return 0.5 * (velocity_t * velocity_t).sum(dim=0).mean().item()


def strain_rate_tensor(
    velocity: FieldArray,
    *,
    spacing: float | Iterable[float] = 1.0,
) -> torch.Tensor:
    """
    Compute ``S_ij = 0.5 * (du_i/dx_j + du_j/dx_i)`` spectrally.

    For incompressible periodic flow, the kinetic-energy dissipation rate is
    ``epsilon = 2 nu <S_ij S_ij>``. ``viscous_statistics`` uses this form.

    Args:
        velocity: Velocity, shape ``(D, *grid)`` or ``(1, D, *grid)``, with D 2 or 3.
        spacing: Grid spacing of the derivatives. One value for every axis or one value
            for each axis. Default 1.0 (lattice units).

    Returns:
        The symmetric strain-rate tensor, shape ``(D, D, *grid)``.
    """
    velocity_t = velocity_tensor(velocity)
    dim = velocity_t.shape[0]
    strain = torch.zeros(
        (dim, dim, *velocity_t.shape[1:]),
        dtype=velocity_t.dtype,
        device=velocity_t.device,
    )
    for i in range(dim):
        for j in range(i, dim):
            dui_dxj = spectral_derivative(velocity_t[i], j, spacing=spacing)
            if i == j:
                strain[i, j] = dui_dxj
            else:
                duj_dxi = spectral_derivative(velocity_t[j], i, spacing=spacing)
                value = 0.5 * (dui_dxj + duj_dxi)
                strain[i, j] = value
                strain[j, i] = value
    return strain


def palinstrophy_from_vorticity(
    vort: FieldArray,
    *,
    spacing: float | Iterable[float] = 1.0,
    non_periodic_axes: Collection[int] = (),
) -> float:
    """
    Return the palinstrophy ``P = 0.5 <grad omega : grad omega>``.

    The gradient follows :func:`neurde.utils.derivatives.derivative` along
    ``non_periodic_axes``. For 2D, ``omega`` is the scalar out-of-plane vorticity. For
    3D, ``omega`` is a vector field of shape ``(3, *grid)``. In 2D viscous decay, the
    enstrophy dissipation is ``2 nu P``. A field of up to three axes is one scalar
    on its grid. A field of four axes is a vector.

    Args:
        vort: The vorticity. A scalar field of shape ``(*grid)`` with at most three
            axes, or a vector field of shape ``(3, *grid)`` for 3D.
        spacing: Grid spacing of the derivatives. One value for every axis or one value
            for each axis. Default 1.0 (lattice units).
        non_periodic_axes: The spatial axes that use finite differences and not the
            Fourier derivative. Default none.

    Returns:
        The spatial mean of ``0.5 * |grad omega|^2``.

    Raises:
        ValueError: If the field has four axes and its first is not 3, or it has more
            than four axes.

    References:
        - [@Kraichnan1967]
        - [@Boffetta2012]
    """
    vort_t = _as_tensor(vort)
    if vort_t.ndim <= 3:
        components = vort_t[None]
    elif vort_t.ndim == 4 and vort_t.shape[0] == 3:
        components = vort_t
    else:
        raise ValueError(
            f"vorticity of shape {tuple(vort_t.shape)} is neither a scalar field "
            "(*grid) nor a vector field (3, *grid)"
        )
    grad_sq = torch.zeros(
        components.shape[1:], dtype=vort_t.dtype, device=vort_t.device
    )
    for component in components:
        for axis in range(component.ndim):
            d_omega = derivative(
                component, axis, spacing=spacing, non_periodic_axes=non_periodic_axes
            )
            grad_sq += d_omega * d_omega
    return 0.5 * grad_sq.mean().item()


def vortex_stretching(
    velocity: FieldArray, *, spacing: float | Iterable[float] = 1.0
) -> float:
    """
    Return the vortex-stretching term ``<omega_i S_ij omega_j>``.

    It is the production term of the 3D enstrophy balance. It vanishes for the 2D
    periodic case, which has a scalar out-of-plane vorticity, so the function returns
    0.0 for a 2D velocity. The LBM diagnostics of [@Dorschner2016] use the 3D enstrophy balance.

    Args:
        velocity: Velocity, shape ``(D, *grid)`` or ``(1, D, *grid)``, with D 2 or 3.
        spacing: Grid spacing of the derivatives. One value for every axis or one value
            for each axis. Default 1.0 (lattice units).

    Returns:
        The spatial mean of ``omega_i S_ij omega_j``, or 0.0 for a 2D velocity.

    References:
        - [@Dorschner2016]
    """
    velocity_t = velocity_tensor(velocity)
    if velocity_t.shape[0] != 3:
        return 0.0

    vort = vorticity(velocity_t, spacing=spacing)
    strain = strain_rate_tensor(velocity_t, spacing=spacing)
    stretch = torch.einsum("i...,ij...,j...->...", vort, strain, vort)
    return stretch.mean().item()


def two_dimensional_cascade_statistics(
    velocity: FieldArray,
    *,
    viscosity: float | None = None,
    spacing: float | Iterable[float] = 1.0,
) -> dict[str, float]:
    """
    Compute the scalar diagnostics for 2D dual-cascade checks.

    The enstrophy is ``Omega = 0.5 * <omega^2>`` and the palinstrophy is
    ``P = 0.5 * <|grad omega|^2>``. With the kinematic viscosity ``nu`` given, the decay
    rates are ``epsilon = 2 nu Omega`` for the kinetic energy and ``2 nu P`` for the
    enstrophy. Kinetic energy and mean-square vorticity are the two inviscid quadratic
    invariants of 2D hydrodynamic turbulence. ``snapshot_diagnostics`` calls this
    function when the velocity has D=2.

    Args:
        velocity: Velocity, shape ``(2, *grid)`` or ``(1, 2, *grid)``.
        viscosity: Kinematic viscosity ``nu``. ``None`` leaves out the decay rates.
        spacing: Grid spacing of the derivatives. One value for every axis or one value
            for each axis. Default 1.0 (lattice units).

    Returns:
        A dict with ``mean_square_vorticity``, ``enstrophy`` and ``palinstrophy``. With
        ``viscosity``, ``energy_dissipation_rate_2d`` and ``enstrophy_dissipation_rate``
        follow.

    Raises:
        ValueError: If the velocity is not 2D.

    References:
        - [@Kraichnan1967]
        - [@Boffetta2012]
    """
    velocity_t = velocity_tensor(velocity)
    if velocity_t.shape[0] != 2:
        raise ValueError(
            "two_dimensional_cascade_statistics requires a 2D velocity field"
        )

    vort = vorticity(velocity_t, spacing=spacing)
    mean_square_vorticity = (vort * vort).mean().item()
    enstrophy = 0.5 * mean_square_vorticity
    palinstrophy = palinstrophy_from_vorticity(vort, spacing=spacing)
    stats = {
        "mean_square_vorticity": mean_square_vorticity,
        "enstrophy": enstrophy,
        "palinstrophy": palinstrophy,
    }
    if viscosity is not None:
        nu = viscosity
        stats["energy_dissipation_rate_2d"] = 2.0 * nu * enstrophy
        stats["enstrophy_dissipation_rate"] = 2.0 * nu * palinstrophy
    return stats


def field_statistics(field: FieldArray, prefix: str) -> dict[str, float]:
    """
    Return the minimum, mean, maximum and RMS fluctuation of a scalar field.

    Args:
        field: Scalar field, shape ``(*grid)``. Leading axes of length 1 are dropped
            when the field has three or more axes.
        prefix: The prefix of each key.

    Returns:
        A dict with ``<prefix>_min``, ``<prefix>_mean``, ``<prefix>_max`` and
        ``<prefix>_rms_fluctuation``. The last is the root mean square of the deviation
        from the mean.
    """
    field_t = _scalar_field_tensor(field)
    mean = field_t.mean().item()
    fluct = field_t - mean
    return {
        f"{prefix}_min": field_t.min().item(),
        f"{prefix}_mean": mean,
        f"{prefix}_max": field_t.max().item(),
        f"{prefix}_rms_fluctuation": (fluct * fluct).mean().sqrt().item(),
    }


def gradient_statistics(
    velocity: FieldArray,
    *,
    spacing: float | Iterable[float] = 1.0,
    non_periodic_axes: Collection[int] = (),
) -> dict[str, float]:
    """
    Return the divergence and vorticity statistics of one velocity field.

    The statistics are the RMS and the largest divergence, and the mean and the RMS
    vorticity. They also include the enstrophy ``0.5 <|omega|^2>``, the palinstrophy and
    the ratio of the RMS divergence to the RMS vorticity.

    The function differentiates every axis spectrally, as a periodic one, except the
    ``non_periodic_axes``. It differences those axes (:mod:`neurde.utils.derivatives`). A
    flow with an inlet or a wall along an axis is not periodic along it.

    Args:
        velocity: Velocity, shape ``(D, *grid)`` or ``(1, D, *grid)``, with D 2 or 3.
        spacing: Grid spacing of the derivatives. One value for every axis or one value
            for each axis. Default 1.0 (lattice units).
        non_periodic_axes: The spatial axes that use finite differences and not the
            Fourier derivative. Default none.

    Returns:
        A dict with ``vorticity_z_mean`` for 2D, or ``vorticity_<axis>_mean`` for each
        component for 3D. It also holds ``divergence_rms``, ``divergence_max_abs``,
        ``vorticity_rms``, ``enstrophy``, ``palinstrophy`` and
        ``divergence_vorticity_ratio``.
    """
    velocity_t = velocity_tensor(velocity)
    div = divergence(velocity_t, spacing=spacing, non_periodic_axes=non_periodic_axes)
    vort = vorticity(velocity_t, spacing=spacing, non_periodic_axes=non_periodic_axes)
    stats: dict[str, float] = {}
    if vort.ndim == div.ndim:
        vort_mag2 = vort * vort
        stats["vorticity_z_mean"] = vort.mean().item()
    else:
        vort_mag2 = (vort * vort).sum(dim=0)
        for axis in range(vort.shape[0]):
            label = (
                SPATIAL_AXIS_NAMES[axis]
                if axis < len(SPATIAL_AXIS_NAMES)
                else str(axis)
            )
            stats[f"vorticity_{label}_mean"] = vort[axis].mean().item()
    div_rms = (div * div).mean().sqrt().item()
    vort_rms = vort_mag2.mean().sqrt().item()
    stats.update(
        {
            "divergence_rms": div_rms,
            "divergence_max_abs": div.abs().max().item(),
            "vorticity_rms": vort_rms,
            "enstrophy": 0.5 * vort_mag2.mean().item(),
            "palinstrophy": palinstrophy_from_vorticity(
                vort, spacing=spacing, non_periodic_axes=non_periodic_axes
            ),
            "divergence_vorticity_ratio": div_rms / max(vort_rms, dtype_eps(float)),
        }
    )
    return stats


def velocity_statistics(
    velocity: FieldArray,
    *,
    lattice_sound_speed: float | None = None,
    spacing: float | Iterable[float] = 1.0,
) -> dict[str, float]:
    """
    Compute the core velocity, divergence and vorticity diagnostics.

    ``turbulent_mach`` is ``sqrt(<u_i u_i>) / c_s`` when ``lattice_sound_speed`` is
    given. ``analyze_rollout`` passes the stamped ``reference_sound_speed`` of the
    rollout. It is a low-Mach diagnostic for LBM and HIT runs and not a definition of
    the compressible turbulent kinetic energy.

    Args:
        velocity: Velocity, shape ``(D, *grid)`` or ``(1, D, *grid)``, with D 2 or 3.
        lattice_sound_speed: The speed of sound ``c_s``, in lattice units. ``None``
            leaves out ``turbulent_mach``.
        spacing: Grid spacing of the derivatives. One value for every axis or one value
            for each axis. Default 1.0 (lattice units).

    Returns:
        A dict with ``kinetic_energy``, ``total_rms_velocity``, ``speed_mean``,
        ``speed_max``, ``mean_kinetic_energy`` (the energy of the mean velocity) and
        ``turbulent_kinetic_energy`` (the rest). It holds ``u_<axis>_mean`` and
        ``u_<axis>_rms`` for each component, the keys of ``gradient_statistics`` and
        ``vortex_stretching``. ``turbulent_mach`` follows when the sound speed is given.
    """
    velocity_t = velocity_tensor(velocity)
    dim = velocity_t.shape[0]
    speed2 = (velocity_t * velocity_t).sum(dim=0)
    speed = speed2.sqrt()
    k_energy = 0.5 * speed2.mean().item()
    total_rms = math.sqrt(2.0 * k_energy)

    stats = {
        "kinetic_energy": k_energy,
        "total_rms_velocity": total_rms,
        "speed_mean": speed.mean().item(),
        "speed_max": speed.max().item(),
    }
    if lattice_sound_speed is not None:
        stats["turbulent_mach"] = total_rms / lattice_sound_speed

    for axis in range(dim):
        label = (
            SPATIAL_AXIS_NAMES[axis] if axis < len(SPATIAL_AXIS_NAMES) else str(axis)
        )
        component = velocity_t[axis]
        stats[f"u_{label}_mean"] = component.mean().item()
        stats[f"u_{label}_rms"] = (component * component).mean().sqrt().item()

    mean_kinetic_energy = 0.5 * sum(
        stats[f"u_{SPATIAL_AXIS_NAMES[axis]}_mean"] ** 2
        for axis in range(min(dim, len(SPATIAL_AXIS_NAMES)))
    )
    stats["mean_kinetic_energy"] = mean_kinetic_energy
    stats["turbulent_kinetic_energy"] = k_energy - mean_kinetic_energy

    stats.update(gradient_statistics(velocity_t, spacing=spacing))
    stats["vortex_stretching"] = vortex_stretching(velocity_t, spacing=spacing)
    return stats


def derivative_shape_statistics(
    velocity: FieldArray,
    *,
    spacing: float | Iterable[float] = 1.0,
) -> dict[str, float]:
    """
    Return the skewness and flatness of ``du_x/dx``.

    The derivative skewness and flatness are::

        S = <a^3> / <a^2>^(3/2),  F = <a^4> / <a^2>^2

    Here ``a = d_x u_x``. They are standard small-scale intermittency diagnostics for
    homogeneous turbulence. Both are 0.0 when the mean square of ``a`` is not positive.

    Args:
        velocity: Velocity, shape ``(D, *grid)`` or ``(1, D, *grid)``, with D 2 or 3.
        spacing: Grid spacing of the derivative. One value for every axis or one value
            for each axis. Default 1.0 (lattice units).

    Returns:
        A dict with ``du_x_dx_skewness`` and ``du_x_dx_flatness``.

    References:
        - [@Pope2000]
    """
    velocity_t = velocity_tensor(velocity)
    dudx = spectral_derivative(velocity_t[0], 0, spacing=spacing)
    second = (dudx * dudx).mean().item()
    if second <= 0.0:
        return {
            "du_x_dx_skewness": 0.0,
            "du_x_dx_flatness": 0.0,
        }
    third = dudx.pow(3).mean().item()
    fourth = dudx.pow(4).mean().item()
    return {
        "du_x_dx_skewness": third / (second**1.5),
        "du_x_dx_flatness": fourth / (second * second),
    }


def viscous_statistics(
    velocity: FieldArray,
    viscosity: float,
    *,
    spacing: float | Iterable[float] = 1.0,
) -> dict[str, float]:
    """
    Compute the standard viscous flow diagnostics.

    The dissipation rate follows from the strain-rate tensor::

        epsilon = 2 nu <S_ij S_ij>

    For isotropic incompressible turbulence, the longitudinal Taylor microscale is::

        lambda_f^2 = D (D + 2) nu u'^2 / epsilon

    Here ``u'^2`` is the mean square of one velocity component, averaged over the
    components and the cells. The function does not subtract the mean velocity, so
    ``u'^2`` includes the energy of a mean flow. The formula gives
    ``lambda_f^2 = 15 nu u'^2 / epsilon`` in 3D and ``lambda_f^2 = 8 nu u'^2 / epsilon``
    in 2D. The 3D form is the definition of [@Pope2000; @Davidson2015] for a zero-mean flow. For a
    flow with a mean, subtract it first, or ``taylor_microscale`` and ``re_lambda``
    read too high.

    Args:
        velocity: Velocity, shape ``(D, *grid)`` or ``(1, D, *grid)``, with D 2 or 3.
        viscosity: Kinematic viscosity ``nu``.
        spacing: Grid spacing of the derivatives. One value for every axis or one value
            for each axis. Default 1.0 (lattice units).

    Returns:
        A dict with ``dissipation_rate``. When ``epsilon`` and ``nu`` are positive,
        ``taylor_microscale``, ``re_lambda`` (``u' lambda_f / nu``) and
        ``kolmogorov_length`` (``(nu^3 / epsilon)^(1/4)``) follow.

    References:
        - [@Pope2000]
        - [@Davidson2015]
    """
    velocity_t = velocity_tensor(velocity)
    dim = velocity_t.shape[0]
    nu = viscosity
    strain = strain_rate_tensor(velocity_t, spacing=spacing)
    epsilon = 2.0 * nu * (strain * strain).sum(dim=(0, 1)).mean().item()

    component_u_rms = math.sqrt((velocity_t * velocity_t).mean().item())

    stats = {"dissipation_rate": epsilon}
    if epsilon > 0.0 and nu > 0.0:
        taylor = math.sqrt(dim * (dim + 2.0) * nu * component_u_rms**2 / epsilon)
        stats.update(
            {
                "taylor_microscale": taylor,
                "re_lambda": component_u_rms * taylor / nu,
                "kolmogorov_length": (nu**3 / epsilon) ** 0.25,
            }
        )
    return stats


def snapshot_diagnostics(
    velocity: FieldArray,
    *,
    density: FieldArray | None = None,
    lattice_sound_speed: float | None = None,
    viscosity: float | None = None,
    spacing: float | Iterable[float] = 1.0,
) -> dict[str, float]:
    """
    Compute the scalar diagnostics of one periodic flow snapshot.

    The hydrodynamic diagnostics depend on D. D=2 adds the 2D enstrophy and palinstrophy
    cascade quantities. D=3 keeps the standard vorticity, strain, dissipation and
    Taylor-scale HIT quantities. The result also holds the derivative shape statistics.

    Args:
        velocity: Velocity, shape ``(D, *grid)`` or ``(1, D, *grid)``, with D 2 or 3.
        density: Density, shape ``(*grid)``. ``None`` leaves out the density statistics.
        lattice_sound_speed: The speed of sound ``c_s``, in lattice units. ``None``
            leaves out ``turbulent_mach``.
        viscosity: Kinematic viscosity ``nu``. ``None`` leaves out the viscous
            statistics.
        spacing: Grid spacing of the derivatives. One value for every axis or one value
            for each axis. Default 1.0 (lattice units).

    Returns:
        The scalar diagnostics by name, from ``velocity_statistics``,
        ``derivative_shape_statistics``, ``two_dimensional_cascade_statistics`` (D=2),
        ``field_statistics`` (density) and ``viscous_statistics`` (viscosity).
    """
    velocity_t = velocity_tensor(velocity)
    stats = velocity_statistics(
        velocity_t, lattice_sound_speed=lattice_sound_speed, spacing=spacing
    )
    stats.update(derivative_shape_statistics(velocity_t, spacing=spacing))
    if velocity_t.shape[0] == 2:
        stats.update(
            two_dimensional_cascade_statistics(
                velocity_t,
                viscosity=viscosity,
                spacing=spacing,
            )
        )
    if density is not None:
        stats.update(field_statistics(density, "density"))
    if viscosity is not None:
        stats.update(viscous_statistics(velocity_t, viscosity, spacing=spacing))
    return stats


def _time_derivative(values: np.ndarray, time: np.ndarray) -> np.ndarray:
    """Return ``np.gradient`` of the values, NaN with fewer than two samples."""
    if len(values) < 2:
        return np.full_like(values, np.nan, dtype=np.float64)
    return np.gradient(values.astype(np.float64), time.astype(np.float64))


def append_balance_statistics(
    series: dict[str, np.ndarray],
    *,
    viscosity: float | None = None,
    time_step: float = 1.0,
) -> dict[str, np.ndarray]:
    """
    Add the energy and enstrophy balance diagnostics to a time series.

    For unforced incompressible periodic decay, the balances are::

        dK/dt = -2 nu Omega,
        dOmega/dt = <omega_i S_ij omega_j> - 2 nu P

    Here ``Omega = 0.5 <omega_i omega_i>`` and
    ``P = 0.5 <partial_j omega_i partial_j omega_i>``. The stretching term is zero in
    2D. These identities motivate the effective-viscosity checks that the study of [@Dorschner2016]
    uses for periodic LBM turbulence. Forced turbulence needs an injection term in the
    balance before the effective viscosity has a meaning. This function includes none.

    Args:
        series: The statistics by name, as arrays with one entry for each step. The keys
            ``step``, ``kinetic_energy``, ``enstrophy``, ``palinstrophy`` and
            ``vortex_stretching`` select the balances.
        viscosity: Kinematic viscosity ``nu``. ``None`` or a value that is not positive
            leaves out the nominal viscosity series.
        time_step: Time per step. The time of an entry is ``step * time_step``.

    Returns:
        A copy of ``series`` with the added keys. ``d_kinetic_energy_dt`` and
        ``effective_viscosity_energy`` (``-dK/dt / (2 Omega)``) need ``kinetic_energy``,
        and the second needs ``enstrophy``. ``d_enstrophy_dt`` and
        ``effective_viscosity_enstrophy`` need ``enstrophy``, and the second needs
        ``palinstrophy``. A positive ``viscosity`` adds ``nominal_viscosity`` and the
        ratio of each effective viscosity to it. A series with no ``step`` key or no
        entries comes back unchanged.

    References:
        - [@Dorschner2016]
    """
    enriched = dict(series)
    if "step" not in enriched or len(enriched["step"]) == 0:
        return enriched

    time = enriched["step"].astype(np.float64) * time_step
    if "kinetic_energy" in enriched:
        d_k_dt = _time_derivative(enriched["kinetic_energy"], time)
        enriched["d_kinetic_energy_dt"] = d_k_dt
        if "enstrophy" in enriched:
            denominator = 2.0 * enriched["enstrophy"]
            enriched["effective_viscosity_energy"] = np.divide(
                -d_k_dt,
                denominator,
                out=np.full_like(d_k_dt, np.nan),
                where=np.abs(denominator) > dtype_eps(denominator),
            )

    if "enstrophy" in enriched:
        d_omega_dt = _time_derivative(enriched["enstrophy"], time)
        enriched["d_enstrophy_dt"] = d_omega_dt
        if "palinstrophy" in enriched:
            stretching = enriched.get(
                "vortex_stretching", np.zeros_like(d_omega_dt, dtype=np.float64)
            )
            denominator = 2.0 * enriched["palinstrophy"]
            enriched["effective_viscosity_enstrophy"] = np.divide(
                stretching - d_omega_dt,
                denominator,
                out=np.full_like(d_omega_dt, np.nan),
                where=np.abs(denominator) > dtype_eps(denominator),
            )

    if viscosity is not None and viscosity > 0.0:
        nu = viscosity
        enriched["nominal_viscosity"] = np.full_like(time, nu, dtype=np.float64)
        for key in ("effective_viscosity_energy", "effective_viscosity_enstrophy"):
            if key in enriched:
                enriched[f"{key}_ratio"] = enriched[key] / nu

    return enriched
