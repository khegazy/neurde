#!/usr/bin/env python3
# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Plot every forced-HIT statistics run found under a directory.

The script reads the ``.json`` and ``.npz`` pairs that ``hit_forced_statistics.py``
writes. It writes two figures and prints a summary table. It finds the runs on disk and
labels them from the parameters that each run recorded. Nothing here needs an edit when
a new configuration is added.

The Pope model spectrum is drawn for reference only. At the Taylor-scale Reynolds
numbers of these validation cases, the compensated panel has no inertial-range plateau.

``hit_forced_statistics.py`` runs the solver. This script only reads its files, so it
needs no solver, no GPU and no Neurde import. That is why it is a separate script.

References:
    - [@Pope2000, Sec. 6.5]: the model spectrum.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypedDict

import matplotlib
import numpy as np
from numpy.typing import NDArray

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# One run's JSON summary (plus its ``npz`` arrays) and one sample of its history.
type Run = dict[str, Any]
type Record = dict[str, Any]


class Entry(TypedDict):
    """
    One run found on disk, with the style of its curves.

    Attributes:
        path: The path of the ``.json`` summary.
        run: The JSON summary of the run plus its ``npz`` arrays under ``npz``.
        label: The legend label, built from the parameters that the run recorded.
        forced: Whether the run used a forcing. The unforced run is the decay control.
        style: The Matplotlib line style: solid for a forced run, dotted for the
            control.
        color: The Matplotlib color: a tab10 color for a forced run, grey for the
            control.
    """

    path: Path
    run: Run
    label: str
    forced: bool
    style: str
    color: str | NDArray[np.float64]


def arguments() -> argparse.Namespace:
    """
    Parse the command line.

    The module docstring is the help text. A ``--tail-fraction`` outside ``(0, 1]`` is a
    parser error.

    Returns:
        The parsed arguments: ``directory``, ``out`` and ``tail_fraction``.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "directory",
        nargs="?",
        default=".",
        help="directory holding <run>.json / <run>.npz pairs (searched recursively)",
    )
    p.add_argument(
        "--out", default=None, help="figure directory (default <dir>/figures)"
    )
    p.add_argument(
        "--tail-fraction",
        type=float,
        default=0.5,
        help="trailing fraction of samples averaged for the stationary statistics",
    )
    args = p.parse_args()
    if not 0 < args.tail_fraction <= 1:
        p.error("--tail-fraction must be in (0, 1]")
    return args


def load(json_path: Path) -> Run | None:
    """
    Load one run: its JSON summary and the ``npz`` arrays beside it.

    Args:
        json_path: The path of the ``.json`` summary. The ``.npz`` has the same stem.

    Returns:
        The summary with the arrays under ``npz``, or ``None`` if the ``.npz`` is
        missing or the run has no samples.
    """
    npz_path = json_path.with_suffix(".npz")
    if not npz_path.exists():
        return None
    run = json.loads(json_path.read_text())
    if not run.get("samples"):
        return None
    run["npz"] = np.load(npz_path)
    return run


def label_for(json_path: Path, run: Run, root: Path) -> str:
    """
    Name a run by its own recorded parameters, not by its file name.

    Args:
        json_path: The path of the ``.json`` summary.
        run: The summary of the run.
        root: The directory that the search started from. The label ends with the path
            of the run below it.

    Returns:
        The label.
    """
    args = run.get("args", {})
    grid = args.get("grid")
    forcing = args.get("forcing", "?")
    parts = [f"{grid}$^3$" if grid else json_path.stem]
    if forcing == "none":
        parts.append("unforced (decay control)")
    else:
        parts.append(forcing.replace("_", "-"))
        if args.get("solenoidal"):
            parts.append("projected")
        application = args.get("application")
        collision = args.get("collision")
        if application:
            parts.append(application)
        if collision:
            parts.append(collision)
    reynolds = args.get("reynolds")
    if reynolds:
        parts.append(f"Re={reynolds:g}")
    stem = str(json_path.relative_to(root).with_suffix(""))
    return f"{' '.join(parts)}  [{stem}]"


def discover(root: Path) -> list[Entry]:
    """
    Find every completed run under a directory and assign its curve style.

    Args:
        root: The directory to search recursively for ``.json`` files.

    Returns:
        One entry for each run that has a matching ``.npz`` and at least one sample, in
        path order.
    """
    loaded: list[tuple[Path, Run]] = []
    for json_path in sorted(root.rglob("*.json")):
        run = load(json_path)
        if run is None:
            continue
        loaded.append((json_path, run))
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(loaded), 1), endpoint=False))
    runs: list[Entry] = []
    for (json_path, run), color in zip(loaded, colors):
        forced = run.get("args", {}).get("forcing", "none") != "none"
        runs.append(
            Entry(
                path=json_path,
                run=run,
                label=label_for(json_path, run, root),
                forced=forced,
                style="-" if forced else ":",
                color=color if forced else "0.5",
            )
        )
    return runs


def tail(run: Run, fraction: float) -> tuple[list[Record], NDArray[np.float64]]:
    """
    Return the trailing samples of a run and their mean spectrum.

    Args:
        run: The run.
        fraction: The trailing fraction of the samples, in ``(0, 1]``.

    Returns:
        The trailing samples and the mean of their shell-summed spectra over time, shape
        ``(nbins,)``.
    """
    samples = run["samples"]
    low = int((1 - fraction) * len(samples))
    return samples[low:], run["npz"]["spectra"][low:].mean(0)


def taylor_microscale(records: Sequence[Record], nu: float) -> float:
    """
    Return the mean Taylor microscale, derived when a run did not record it.

    Runs written before the scale was stored still carry ``u'`` and ``eps``. In three
    dimensions ``lambda^2 = 15 nu u'^2 / eps``, so the scale is recoverable.

    Args:
        records: The samples to average.
        nu: The lattice kinematic viscosity of the run.

    Returns:
        The mean microscale, or NaN if no sample gives one.

    References:
        - [@Pope2000, Sec. 6]
    """
    values = []
    for record in records:
        stored = record.get("taylor_microscale")
        if stored is not None and np.isfinite(stored):
            values.append(stored)
            continue
        eps, u_rms = record.get("eps"), record.get("u_rms")
        if eps and u_rms and np.isfinite(eps) and eps > 0:
            values.append(np.sqrt(15.0 * nu * u_rms**2 / eps))
    return float(np.mean(values)) if values else float("nan")


def mean_of(records: Sequence[Record], key: str) -> float:
    """
    Return the mean of one key over the samples, skipping missing and non-finite values.

    Args:
        records: The samples.
        key: The key to average.

    Returns:
        The mean, or NaN if no sample has a finite value.
    """
    values = [
        record[key]
        for record in records
        if record.get(key) is not None and np.isfinite(record[key])
    ]
    return float(np.mean(values)) if values else float("nan")


def pope(
    k: NDArray[np.float64], eps: float, nu: float, L: float
) -> NDArray[np.float64]:
    """
    Return the Pope model spectrum.

    The constants are the ones of the model: ``C = 1.5``, ``beta = 5.2``, ``cL = 6.78``,
    ``ceta = 0.40`` and ``p0 = 2``. The wavenumber has a floor of ``1e-12``.

    Args:
        k: The physical wavenumbers.
        eps: The dissipation rate.
        nu: The kinematic viscosity.
        L: The integral length scale.

    Returns:
        The spectral density ``E(k)``, shaped like *k*.
    """
    C, beta, cL, ceta, p0 = 1.5, 5.2, 6.78, 0.40, 2.0
    eta = (nu**3 / eps) ** 0.25
    kk = np.maximum(k, 1e-12)
    fL = (kk * L / np.sqrt((kk * L) ** 2 + cL)) ** (5.0 / 3.0 + p0)
    fe = np.exp(-beta * (((kk * eta) ** 4 + ceta**4) ** 0.25 - ceta))
    return C * eps ** (2.0 / 3.0) * kk ** (-5.0 / 3.0) * fL * fe


def spectra_figure(runs: Sequence[Entry], out: Path, fraction: float) -> None:
    """
    Write ``spectra.png`` with three spectrum panels.

    The first panel draws the mean spectrum of each run over the trailing fraction of
    its samples. It adds the Pope model spectrum and a ``k^{-5/3}`` guide. The second
    panel is the spectrum compensated by ``eps^{-2/3} k^{5/3}``. The third panel shows
    the spectra at up to six steps of the run with the most samples, as the approach to
    stationarity.

    Args:
        runs: The runs to draw.
        out: The directory of the figure.
        fraction: The trailing fraction of the samples that the mean spectra use.
    """
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.9))
    averaged_steps = 0
    for entry in runs:
        run = entry["run"]
        records, energy = tail(run, fraction)
        averaged_steps = max(averaged_steps, records[-1]["step"] - records[0]["step"])
        k = run["npz"]["k"]
        # The npz stores shell-summed energy (sum over shells = K). Pope's model
        # spectrum and the compensated C_K line are spectral densities, so
        # divide by the shell width dk = 2*pi/N before comparing.
        energy = energy / float(k[1] - k[0])
        keep = (k > 0) & (energy > 0)
        ax[0].loglog(
            k[keep],
            energy[keep],
            entry["style"],
            color=entry["color"],
            lw=1.8,
            label=entry["label"],
        )
        eps = mean_of(records, "eps")
        if eps > 0:
            ax[1].semilogx(
                k[keep],
                eps ** (-2 / 3) * k[keep] ** (5 / 3) * energy[keep],
                entry["style"],
                color=entry["color"],
                lw=1.8,
            )

    reference = next((entry for entry in runs if entry["forced"]), runs[0])
    run = reference["run"]
    records, energy = tail(run, fraction)
    k = run["npz"]["k"]
    energy = energy / float(k[1] - k[0])
    keep = k > 0
    eps, nu, L = mean_of(records, "eps"), run["nu"], mean_of(records, "L_int")
    if eps > 0 and np.isfinite(L):
        ax[0].loglog(
            k[keep],
            pope(k[keep], eps, nu, L),
            "k-",
            lw=1.3,
            alpha=0.6,
            label="Pope model spectrum",
        )
    guide = k[keep][2:12]
    if len(guide) > 1:
        ax[0].loglog(
            guide,
            energy[keep][2] * (guide / guide[0]) ** (-5 / 3),
            "k--",
            lw=1.1,
            alpha=0.7,
            label=r"$k^{-5/3}$",
        )
    ax[0].set(
        xlabel="$k$",
        ylabel="$E(k)$",
        title=f"Energy spectrum\n(mean over last {averaged_steps} steps)",
    )
    ax[0].legend(fontsize=7)
    ax[0].grid(alpha=0.25, which="both")
    ax[1].axhline(1.5, color="k", ls="--", lw=1)
    ax[1].text(
        0.97, 0.93, "$C_K=1.5$", transform=ax[1].transAxes, ha="right", fontsize=8
    )
    ax[1].set(
        xlabel="$k$",
        ylabel=r"$\varepsilon^{-2/3}k^{5/3}E(k)$",
        title="Compensated\n(NO plateau expected at these $Re_\\lambda$)",
    )
    ax[1].grid(alpha=0.25, which="both")

    # Approach to stationarity, shown for whichever run sampled the longest.
    longest = max(runs, key=lambda entry: len(entry["run"]["samples"]))
    spectra = longest["run"]["npz"]["spectra"]
    steps = longest["run"]["npz"]["steps"]
    k = longest["run"]["npz"]["k"]
    shown = np.unique(np.linspace(0, len(steps) - 1, 6).astype(int))
    for index in shown:
        keep = (k > 0) & (spectra[index] > 0)
        ax[2].loglog(
            k[keep],
            spectra[index][keep],
            lw=1.4,
            alpha=0.85,
            color=plt.cm.viridis(index / max(len(steps) - 1, 1)),
            label=f"step {steps[index]}",
        )
    ax[2].set(
        xlabel="$k$",
        ylabel="$E(k)$",
        title=f"{longest['label'].split('  [')[0]}:\napproach to stationarity",
    )
    ax[2].legend(fontsize=6.5)
    ax[2].grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(out / "spectra.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def history_figure(runs: Sequence[Entry], out: Path) -> None:
    """
    Write ``history.png``: six time histories of every run.

    The panels show the kinetic energy, the dilatational fraction, the Taylor-scale
    Reynolds number, ``k_max eta``, the density excursion, and the Taylor microscale
    with the Kolmogorov scale.

    Args:
        runs: The runs to draw.
        out: The directory of the figure.
    """
    fig, ax = plt.subplots(1, 6, figsize=(28.5, 4.2))
    for entry in runs:
        samples = entry["run"]["samples"]
        step = [sample["step"] for sample in samples]
        style, color = entry["style"], entry["color"]
        ax[0].semilogy(
            step,
            [sample["K"] for sample in samples],
            style,
            color=color,
            lw=1.6,
            label=entry["label"],
        )
        ax[1].semilogy(
            step,
            [sample["dilatational_fraction"] for sample in samples],
            style,
            color=color,
            lw=1.6,
        )
        ax[2].plot(
            step,
            [sample["re_lambda"] for sample in samples],
            style,
            color=color,
            lw=1.6,
        )
        ax[3].plot(
            step,
            [sample["k_max_eta"] for sample in samples],
            style,
            color=color,
            lw=1.6,
        )
        ax[4].plot(
            step,
            [sample["density_max"] - sample["density_min"] for sample in samples],
            style,
            color=color,
            lw=1.6,
        )
        nu = entry["run"]["nu"]
        microscale = [
            sample.get("taylor_microscale")
            or (
                np.sqrt(15.0 * nu * sample["u_rms"] ** 2 / sample["eps"])
                if sample.get("eps")
                else np.nan
            )
            for sample in samples
        ]
        ax[5].plot(step, microscale, style, color=color, lw=1.6)
        ax[5].plot(
            step,
            [sample["eta"] for sample in samples],
            style,
            color=color,
            lw=1.0,
            alpha=0.45,
        )
    ax[0].set(
        xlabel="step",
        ylabel="$K$",
        title="Kinetic energy\n(forced runs plateau, control decays)",
    )
    ax[0].legend(fontsize=6.4)
    ax[1].axhline(1e-2, color="k", ls="--", lw=0.9)
    ax[1].set(
        xlabel="step",
        ylabel="dilatational fraction",
        title="Acoustic contamination\n(projection keeps this small)",
    )
    # A solenoidal initial condition starts at machine-zero divergence, which
    # would autoscale this axis over thirty useless decades. Floor it just below
    # the smallest value the run actually settles at.
    settled = [
        sample["dilatational_fraction"]
        for entry in runs
        for sample in entry["run"]["samples"][1:]
        if sample["dilatational_fraction"] > 0
    ]
    if settled:
        ax[1].set_ylim(min(settled) / 3.0, 1.0)
    ax[2].set(
        xlabel="step", ylabel=r"$Re_\lambda$", title="Taylor-scale Reynolds number"
    )
    ax[3].axhline(1.0, color="k", ls="--", lw=0.9)
    ax[3].set(
        xlabel="step",
        ylabel=r"$k_{max}\eta$",
        title="Resolution\n($>1$ = DNS-resolved)",
    )
    ax[4].set_yscale("log")
    ax[4].set(
        xlabel="step",
        ylabel=r"$\rho_{max}-\rho_{min}$",
        title="Density excursion\n(weakly compressible needs small)",
    )
    ax[5].set_yscale("log")
    ax[5].set(
        xlabel="step",
        ylabel=r"$\lambda$,  $\eta$",
        title=(
            "Taylor microscale (bold)\nand Kolmogorov scale (faint): "
            r"$\lambda/\eta \sim Re_\lambda^{1/2}$"
        ),
    )
    for axis in ax:
        axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "history.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def summary(runs: Sequence[Entry], fraction: float) -> None:
    """
    Print one table row of stationary statistics for each run.

    Each statistic is the mean over the trailing fraction of the samples.

    Args:
        runs: The runs to tabulate.
        fraction: The trailing fraction of the samples to average.
    """
    print(
        f"\n{'run':52s} {'u_rms':>7s} {'Ma_t':>6s} {'Re_lam':>7s} {'lambda':>7s} "
        f"{'eta':>7s} {'kmax_eta':>8s} {'L_int':>6s} {'dil':>9s} {'rho range':>18s}"
    )
    for entry in runs:
        records, _ = tail(entry["run"], fraction)
        name = entry["label"].replace("$", "").replace("^3", "")
        print(
            f"{name[:52]:52s} {mean_of(records, 'u_rms'):7.4f} "
            f"{mean_of(records, 'mach_t'):6.4f} {mean_of(records, 're_lambda'):7.1f} "
            f"{taylor_microscale(records, entry['run']['nu']):7.3f} "
            f"{mean_of(records, 'eta'):7.4f} "
            f"{mean_of(records, 'k_max_eta'):8.3f} {mean_of(records, 'L_int'):6.2f} "
            f"{mean_of(records, 'dilatational_fraction'):9.2e} "
            f"[{min(r['density_min'] for r in records):.5f},"
            f"{max(r['density_max'] for r in records):.5f}]"
        )


def main() -> None:
    """
    Plot the runs found under the directory of the command line.

    The function writes both figures and prints the summary table.

    Raises:
        SystemExit: If the directory holds no completed run.
    """
    args = arguments()
    root = Path(args.directory)
    runs = discover(root)
    if not runs:
        raise SystemExit(
            f"no completed forced-HIT runs under {root}: expected <run>.json with a "
            "matching <run>.npz from hit_forced_statistics.py"
        )
    out = Path(args.out) if args.out else root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    spectra_figure(runs, out, args.tail_fraction)
    history_figure(runs, out)
    print(f"wrote {out / 'spectra.png'} and {out / 'history.png'}")
    summary(runs, args.tail_fraction)


if __name__ == "__main__":
    main()
