#!/usr/bin/env python3
# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Run forced 3D HIT toward statistical stationarity and measure E(k).

The script runs the weakly compressible D3Q27 solver with BGK or entropic collision. It
uses either forcing law, or none for the decay control. It samples the shell-averaged
energy spectrum and the standard turbulence scales along the way. It writes a JSON
summary and an ``npz`` of the raw spectra.

``hit_forced_figures.py`` plots the files that this script writes. The script is
separate from the package because it composes one case, runs it on a device and owns the
output format that the plots read.

Conventions:

- ``u_rms`` is the rms of a single component. It matches the Passot-Pouquet initial
  condition in ``simulations/homogeneous_isotropic_turbulence/initialize.py``
  [@Pope2000, Sec. 6]. ``K = (3/2) u_rms^2``.
- The script reports both the integer mode index ``n`` and the physical wavenumber
  ``k = 2*pi*n/L``. The box length in lattice units is ``L = N``, with resolution 1, so
  ``k_max = pi``.
- The dissipation is evaluated spectrally and exactly for each mode,
  ``eps = 2*nu*sum_k |k|^2 E_k`` over every retained wavevector. The integer-rounded
  shells would bias ``eps`` low by a few percent. For an incompressible field the sum
  equals ``2*nu*<S_ij S_ij>``.
- ``u_rms`` and ``mach_t`` use the single-component convention above. ``u_rms_total``
  and ``mach_t_total`` use the all-component ``sqrt(<u_i u_i>)`` convention of the keys
  ``total_rms_velocity`` and ``turbulent_mach`` of
  ``neurde.diagnostics.periodic.numerics.velocity_statistics``. They are larger by
  ``sqrt(3)``. The script computes them itself and does not call that function.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from neurde import build_solver
from neurde.api.config import DiscretizationConfig, NeurdeRunConfig
from neurde.api.core import Fields, tensor_to_numpy
from neurde.api.initialization import run_initialize
from neurde.api.physics import WeaklyCompressibleIsothermalFluids, freestream_speed
from neurde.api.runtime import (
    NeurdeProcessLog,
    build_domain_decomposition,
    compose_run_config,
    make_process_config,
)
from neurde.api.solvers import KineticSolver, StepResult


def arguments() -> argparse.Namespace:
    """
    Parse the command line.

    The module docstring is the help text.

    Returns:
        The parsed arguments. ``--out`` is required.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grid", type=int, default=128)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--sample-every", type=int, default=100)
    p.add_argument(
        "--forcing", choices=("linear", "random_modes", "none"), default="linear"
    )
    p.add_argument("--rate", type=float, default=7.9e-4)
    p.add_argument("--seed", type=int, default=1729)
    p.add_argument("--correlation-time", type=float, default=4.0)
    p.add_argument("--variance", type=float, default=1e-8)
    p.add_argument("--maximum-mode", type=float, default=2.0)
    p.add_argument("--reynolds", type=float, default=1000.0)
    p.add_argument("--mach", type=float, default=0.1)
    p.add_argument("--solenoidal", action="store_true")
    p.add_argument(
        "--rate-policy",
        choices=("constant", "k_feedback", "bassenne", "component_bassenne"),
        default="constant",
    )
    p.add_argument(
        "--target-u-rms",
        type=float,
        default=None,
        help="Single-component u' target for adaptive linear forcing policies.",
    )
    p.add_argument(
        "--target-kinetic-energy",
        type=float,
        default=None,
        help="Turbulent kinetic energy target K for adaptive linear forcing policies.",
    )
    p.add_argument(
        "--gain",
        type=float,
        default=None,
        help="Bassenne proportional gain G (default: the gain of the forcing config).",
    )
    p.add_argument(
        "--integral-time",
        type=float,
        default=None,
        help="Optional Bassenne integral-time override t_inf.",
    )
    p.add_argument("--collision", choices=("bgk", "entropic"), default="bgk")
    p.add_argument("--device", default="cuda")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--out", type=str, required=True)
    return p.parse_args()


def build(
    args: argparse.Namespace, device: torch.device
) -> tuple[NeurdeRunConfig, KineticSolver, DiscretizationConfig]:
    """
    Compose the HIT case from the arguments and build its single-rank solver.

    The function starts from ``homogeneous_isotropic_turbulence/Re-50k_Ma-1en1_3d`` and
    overrides the grid, the number of steps, the Reynolds and Mach numbers, the
    collision and the forcing. The domain is periodic and cubic.

    Args:
        args: The parsed arguments.
        device: The device of the run.

    Returns:
        The composed run configuration, the solver and the discretization.

    Raises:
        TypeError: If the solver is not a kinetic solver.
    """
    n = args.grid
    overrides = [
        "case=homogeneous_isotropic_turbulence/Re-50k_Ma-1en1_3d",
        "task=simulate",
        f"case.discretization.spatial.grid=[{n},{n},{n}]",
        f"case.discretization.temporal.grid={args.steps}",
        f"case.physics.parameters.reynolds={args.reynolds}",
        f"case.physics.parameters.mach={args.mach}",
        "++case.equilibrium_closure.F=polynomial",
    ]
    if args.collision == "bgk":
        overrides += [
            "collision@case.collision=bgk",
            "++case.collision.stabilizer=null",
        ]
    if args.forcing == "linear":
        overrides += [
            "+case.physics.forcing_term.type=linear",
            f"+case.physics.forcing_term.rate={args.rate}",
            f"+case.physics.forcing_term.solenoidal={str(args.solenoidal).lower()}",
        ]
        if args.rate_policy != "constant":
            overrides.append(
                f"+case.physics.forcing_term.rate_policy={args.rate_policy}"
            )
            if args.target_kinetic_energy is not None:
                overrides.append(
                    "+case.physics.forcing_term.target_kinetic_energy="
                    f"{args.target_kinetic_energy}"
                )
            elif args.target_u_rms is not None:
                overrides.append(
                    f"+case.physics.forcing_term.target_u_rms={args.target_u_rms}"
                )
            else:
                overrides.append(
                    f"+case.physics.forcing_term.target_u_rms={args.mach / 3.0}"
                )
            if args.rate_policy in {"bassenne", "component_bassenne"}:
                if args.gain is not None:
                    overrides.append(f"+case.physics.forcing_term.gain={args.gain}")
                if args.integral_time is not None:
                    overrides.append(
                        f"+case.physics.forcing_term.integral_time={args.integral_time}"
                    )
    elif args.forcing == "random_modes":
        overrides += [
            "+case.physics.forcing_term.type=random_modes",
            f"+case.physics.forcing_term.seed={args.seed}",
            f"+case.physics.forcing_term.correlation_time={args.correlation_time}",
            f"+case.physics.forcing_term.variance={args.variance}",
            f"+case.physics.forcing_term.maximum_mode={args.maximum_mode}",
        ]
    run_cfg = compose_run_config(overrides)
    disc = run_cfg.case.discretization
    process = make_process_config(rank=0, world_size=1, device=device)
    process.domain_decomposition = build_domain_decomposition(
        [n] * 3, process, periodic=True
    )
    solver = build_solver(
        run_cfg,
        discretization=disc,
        compile=args.compile,
        process_config=process,
        logger=NeurdeProcessLog("neurde.hit3d"),
    )
    solver.eval()
    if not isinstance(solver, KineticSolver):
        raise TypeError(f"expected a kinetic solver, got {type(solver).__name__}")
    return run_cfg, solver, disc


class Spectra:
    """
    The shell bins and wavenumber grids of a cubic periodic grid.

    The class also computes the spectral diagnostics of a velocity field.

    Args:
        n: The number of cells along each axis.
        device: The device of the arrays.
        dtype: The floating-point type of the arrays.

    Attributes:
        n: The number of cells along each axis.
        n2: The squared integer mode index ``|n|^2`` of every mode, shape ``(n, n, n)``.
        shell: The integer shell of every mode, ``round(|n|)`` clamped to ``nbins - 1``.
        nbins: The number of shells, ``n // 2 + 1``.
        flat_shell: The flattened ``shell``.
        index: The shell indices ``0 ... nbins - 1`` as a tensor of the grid's dtype.
        k: The physical wavenumber ``2 pi index / n`` of each shell.
        kk: The three integer mode-index grids.
        kphys: The three physical wavevector components ``2 pi n_i / n``.
        kphys2: The squared physical wavenumber ``|k|^2`` of every mode.
    """

    def __init__(self, n: int, device: torch.device, dtype: torch.dtype) -> None:
        modes = [
            torch.fft.fftfreq(n, d=1 / n, device=device, dtype=dtype) for _ in range(3)
        ]
        kk = torch.meshgrid(*modes, indexing="ij")
        self.n2 = torch.stack([k**2 for k in kk]).sum(0)
        self.shell = torch.round(torch.sqrt(self.n2)).long()
        self.nbins = int(n // 2) + 1
        self.shell = self.shell.clamp(max=self.nbins - 1)
        self.flat_shell = self.shell.flatten()
        self.n = n
        self.index = torch.arange(self.nbins, device=device, dtype=dtype)
        # physical wavenumber of each integer shell, k = 2*pi*index/L, L = n
        self.k = 2 * math.pi * self.index / n
        self.kk = kk
        # physical wavevector components, k_i = 2*pi*n_i/L with L = n
        self.kphys = [2 * math.pi * component / n for component in kk]
        self.kphys2 = sum(component**2 for component in self.kphys)

    def gradient_diagnostics(
        self, velocity: torch.Tensor
    ) -> tuple[list[float], list[float], torch.Tensor]:
        """
        Return the derivative skewness and flatness and the vorticity.

        The derivative skewness is ``S = <(du_x/dx)^3> / <(du_x/dx)^2>^(3/2)``. It is
        the classical non-Gaussianity check for HIT. Vortex stretching drives it to
        about -0.5, and it is insensitive to the details of the forcing. It therefore
        tests the turbulence and not the injection. The function returns one value for
        each of the three axes, ``du_i/dx_i``. It evaluates the vorticity ``curl u``
        spectrally on the same field. See [@Pope2000, Sec. 6].

        Args:
            velocity: The velocity fluctuation, shape ``(3, n, n, n)``.

        Returns:
            The skewness of each axis, the flatness of each axis and the vorticity,
            shape ``(3, n, n, n)``.
        """
        dims = (1, 2, 3)
        uhat = torch.fft.fftn(velocity, dim=dims)
        skew, flat = [], []
        for axis in range(3):
            derivative = torch.fft.ifftn(
                1j * self.kphys[axis] * uhat[axis], dim=(0, 1, 2)
            ).real
            variance = (derivative**2).mean()
            skew.append(float((derivative**3).mean() / variance**1.5))
            flat.append(float((derivative**4).mean() / variance**2))
        # vorticity = curl u, evaluated spectrally on the same field
        curl = []
        for axis in range(3):
            a, b = (axis + 1) % 3, (axis + 2) % 3
            curl.append(
                torch.fft.ifftn(
                    1j * (self.kphys[a] * uhat[b] - self.kphys[b] * uhat[a]),
                    dim=(0, 1, 2),
                ).real
            )
        vorticity = torch.stack(curl)
        return skew, flat, vorticity

    def energy(
        self, velocity: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Return the shell spectrum, the dilatational spectrum and ``sum k^2 E``.

        The shell spectrum ``E(index)`` has ``sum(E) = K = 0.5*<|u'|^2>``. The
        dilatational spectrum is the part of the energy along ``k``. The sum
        ``sum_k |k|^2 E_k`` is exact for each mode, which the dissipation rate needs.
        Binning ``k^2`` by integer shell would bias it.

        Args:
            velocity: The velocity, shape ``(3, n, n, n)``. The function removes the
                mean.

        Returns:
            The shell spectrum, shape ``(nbins,)``, the dilatational shell spectrum,
            shape ``(nbins,)``, and the sum, a scalar tensor.
        """
        dims = (1, 2, 3)
        fluct = velocity - velocity.mean(dim=dims, keepdim=True)
        uhat = torch.fft.fftn(fluct, dim=dims)
        cells = self.n**3
        mode_energy = 0.5 * (uhat.abs() ** 2).sum(0) / cells**2
        spectrum = torch.bincount(
            self.flat_shell, mode_energy.flatten(), minlength=self.nbins
        )
        k2_energy = (self.kphys2 * mode_energy).sum()
        # solenoidal / dilatational split
        div_hat = torch.stack([k * uhat[i] for i, k in enumerate(self.kk)]).sum(0)
        long_energy = torch.where(
            self.n2 > 0,
            0.5 * div_hat.abs() ** 2 / self.n2 / cells**2,
            torch.zeros_like(self.n2),
        )
        dil = torch.bincount(
            self.flat_shell, long_energy.flatten(), minlength=self.nbins
        )
        return spectrum, dil, k2_energy


def diagnostics(
    solver: KineticSolver,
    observables: Mapping[str, torch.Tensor],
    spec: Spectra,
    nu: float,
) -> dict[str, Any]:
    """
    Return the turbulence statistics of one sample of the run.

    All quantities are in lattice units. The keys are:

    - ``K``: the kinetic energy of the fluctuation.
    - ``u_rms``, ``mach_t``: the rms of a single component and its Mach number.
    - ``u_rms_total``, ``mach_t_total``: the all-component ``sqrt(2K)`` and its Mach
      number.
    - ``eps``, ``taylor_microscale``, ``re_lambda``, ``eta``, ``k_max_eta``, ``L_int``:
      the dissipation rate, the Taylor microscale, the Taylor-scale Reynolds number, the
      Kolmogorov scale, ``pi eta`` and the integral scale.
    - ``dilatational_fraction``: the dilatational energy over ``K``.
    - ``density_min``, ``density_max``, ``density_mean``, ``density_std``: the density
      statistics.
    - ``component_energy``: ``<u_i^2>`` of the three components.
    - ``derivative_skewness``, ``derivative_flatness``, ``enstrophy``: the gradient
      statistics.
    - ``spectrum``, ``dilatational_spectrum``: the shell spectra as NumPy arrays.

    Args:
        solver: The solver of the run. It gives the sound speed.
        observables: The observables of the sample, with ``velocity`` and ``density``.
        spec: The shell bins of the grid.
        nu: The lattice kinematic viscosity.

    Returns:
        The statistics by key.
    """
    velocity = observables["velocity"][0]
    density = observables["density"][0, 0]
    E, Edil, k2_energy = spec.energy(velocity)
    fluctuation = velocity - velocity.mean(dim=(1, 2, 3), keepdim=True)
    skew, flat, vorticity = spec.gradient_diagnostics(fluctuation)
    K = float(E.sum())
    u_rms = math.sqrt(2.0 * K / 3.0)
    # eps = 2 nu sum_k |k|^2 E_k over every mode (spectral, exact for the
    # resolved field; the shell-binned sum(k_shell^2 * E) is a few percent low)
    eps = float(2.0 * nu * k2_energy)
    lam = math.sqrt(15.0 * nu * u_rms**2 / eps) if eps > 0 else float("nan")
    re_lambda = u_rms * lam / nu
    eta = (nu**3 / eps) ** 0.25 if eps > 0 else float("nan")
    # integral scale L11 = (pi/(2 u'^2)) * int E(k)/k dk
    k = spec.k
    nonzero = k > 0
    L_int = (
        float(math.pi / (2.0 * u_rms**2) * (E[nonzero] / k[nonzero]).sum())
        if eps > 0
        else float("nan")
    )
    return {
        "K": K,
        "u_rms": u_rms,
        "mach_t": u_rms
        / float(solver.physics.physics_parameters.as_mapping()["fluid_sound_speed"]),
        # All-component convention sqrt(<u_i u_i>) = sqrt(2K), as used by
        # neurde.diagnostics.periodic.numerics.velocity_statistics
        # (total_rms_velocity / turbulent_mach); larger than the single-component
        # u_rms / mach_t above by sqrt(3).
        "u_rms_total": math.sqrt(2.0 * K),
        "mach_t_total": math.sqrt(2.0 * K)
        / float(solver.physics.physics_parameters.as_mapping()["fluid_sound_speed"]),
        "eps": eps,
        # lambda^2 = 15 nu u'^2 / eps (3D). Re_lambda is built from it, so
        # recording it lets a reader check the scale separation lambda / eta
        # rather than only the Reynolds number it produces.
        "taylor_microscale": lam,
        "re_lambda": re_lambda,
        "eta": eta,
        "k_max_eta": math.pi * eta,
        "L_int": L_int,
        "dilatational_fraction": float(Edil.sum() / max(K, 1e-300)),
        "density_min": float(density.min()),
        "density_max": float(density.max()),
        "density_mean": float(density.mean()),
        "density_std": float(density.std()),
        # <u_i^2> per component; isotropy requires all three to agree
        "component_energy": [
            float((velocity[i] - velocity[i].mean()).pow(2).mean()) for i in range(3)
        ],
        "derivative_skewness": skew,
        "derivative_flatness": flat,
        "enstrophy": float(0.5 * (vorticity**2).sum(0).mean()),
        "spectrum": tensor_to_numpy(E).astype(np.float64),
        "dilatational_spectrum": tensor_to_numpy(Edil).astype(np.float64),
    }


def main() -> None:
    """
    Run the case, sample the diagnostics and write the JSON and ``npz`` files.

    The function steps the solver and samples every ``--sample-every`` steps. A
    sample with a non-finite ``K`` or a non-positive minimum density stops the run with
    a ``RuntimeError``. The ``npz`` holds the spectra, the steps, the ``k`` and
    ``index`` arrays and mid-plane slices of the final field. The JSON holds the
    arguments, ``nu``, ``cs``, ``tau`` and the samples.

    Raises:
        TypeError: If the physics is not the weakly compressible isothermal physics.
    """
    args = arguments()
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    run_cfg, solver, disc = build(args, device)
    nu = float(solver.physics.require_kinematic_viscosity_lattice())
    cs = float(solver.physics.physics_parameters.as_mapping()["fluid_sound_speed"])
    physics = solver.physics
    if not isinstance(physics, WeaklyCompressibleIsothermalFluids):
        raise TypeError(
            f"expected the weakly compressible physics, got {type(physics)}"
        )
    tau = float(physics.get_collision_time_scale())
    print(
        f"# grid={args.grid} steps={args.steps} forcing={args.forcing} "
        f"rate={args.rate} Re={args.reynolds}",
        flush=True,
    )
    print(
        f"# nu={nu:.6e} cs={cs:.6f} tau={tau:.6f} "
        f"u_init={freestream_speed(solver.physics):.6f}",
        flush=True,
    )

    ic = run_initialize(solver, run_cfg, disc)
    fields = ic.fields
    spec = Spectra(args.grid, device, fields.observables["velocity"].dtype)

    samples = []
    final = {}
    t0 = time.time()

    def capture(*, step_index: int, fields: Fields, **_: object) -> None:
        if step_index % args.sample_every and step_index != args.steps:
            return
        observables = fields.observables
        if step_index == args.steps:
            final["velocity"] = observables["velocity"][0].detach().clone()
            final["density"] = observables["density"][0, 0].detach().clone()
        d = diagnostics(solver, observables, spec, nu)
        d["step"] = step_index
        d["wall"] = time.time() - t0
        samples.append(d)
        print(
            f"step {step_index:7d}  K={d['K']:.6e}  u'={d['u_rms']:.5f}  "
            f"Ma_t={d['mach_t']:.4f}  eps={d['eps']:.4e}  "
            f"Re_lam={d['re_lambda']:6.1f}  k_max_eta={d['k_max_eta']:.3f}  "
            f"L={d['L_int']:6.2f}  dil={d['dilatational_fraction']:.2e}  "
            f"rho=[{d['density_min']:.5f},{d['density_max']:.5f}]  "
            f"{d['wall']:.0f}s",
            flush=True,
        )
        if not math.isfinite(d["K"]) or d["density_min"] <= 0:
            raise RuntimeError(f"run diverged at step {step_index}")

    d0 = diagnostics(solver, fields.observables, spec, nu)
    d0["step"] = 0
    d0["wall"] = 0.0
    samples.append(d0)
    print(
        f"step       0  K={d0['K']:.6e}  u'={d0['u_rms']:.5f}  "
        f"Ma_t={d0['mach_t']:.4f}  eps={d0['eps']:.4e}  "
        f"Re_lam={d0['re_lambda']:6.1f}  L={d0['L_int']:6.2f}",
        flush=True,
    )

    host_step = solver.advance
    accepted = 0

    def observed_step(fields: Fields, *, t_end: float | None = None) -> StepResult:
        nonlocal accepted
        result = host_step(fields, t_end=t_end)
        if result.accepted:
            accepted += 1
            capture(step_index=accepted, fields=result.fields)
        return result

    solver.advance = observed_step
    try:
        with torch.no_grad():
            solver(
                fields,
                pred_length=args.steps,
                record_forecast=False,
                save_results=False,
                population_corrector=ic.population_corrector,
            )
    finally:
        del solver.step

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    spectra = np.stack([s.pop("spectrum") for s in samples])
    dil_spectra = np.stack([s.pop("dilatational_spectrum") for s in samples])
    # Mid-plane slices of the final field, so the run can be inspected rather
    # than only summarized. One plane of a 128^3 run is 64 KiB in float32.
    velocity = final["velocity"]
    density = final["density"]
    fluctuation = velocity - velocity.mean(dim=(1, 2, 3), keepdim=True)
    _, _, vorticity = spec.gradient_diagnostics(fluctuation)
    mid = args.grid // 2
    slices = {
        "slice_velocity_x": velocity[0, mid],
        "slice_velocity_y": velocity[1, mid],
        "slice_velocity_z": velocity[2, mid],
        "slice_density": density[mid],
        "slice_vorticity_magnitude": vorticity.pow(2).sum(0)[mid].sqrt(),
    }
    np.savez_compressed(
        out.with_suffix(".npz"),
        spectra=spectra,
        dilatational_spectra=dil_spectra,
        steps=np.array([s["step"] for s in samples]),
        allow_pickle=False,
        k=spec.k.cpu().numpy(),
        index=spec.index.cpu().numpy(),
        **{
            name: tensor_to_numpy(field).astype(np.float32)
            for name, field in slices.items()
        },
    )
    out.with_suffix(".json").write_text(
        json.dumps(
            {
                "args": vars(args),
                "nu": nu,
                "cs": cs,
                "tau": tau,
                "samples": samples,
            },
            indent=2,
        )
    )
    print(f"# wrote {out.with_suffix('.json')} and {out.with_suffix('.npz')}")


if __name__ == "__main__":
    main()
