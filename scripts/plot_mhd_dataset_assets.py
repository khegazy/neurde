# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Figures of the compressible-MHD parameter-generalization dataset for a slide deck.

The figures show the regime space, every field of one regime and the three resolutions
of one state. They also show three regimes side by side and the decay of one flow. The
script reads the manifest and the rollouts through ``NeurdeDataset``. It also writes
``summary.json``, the numbers for the slides. Run it as::

    python scripts/plot_mhd_dataset_assets.py --root datasets --out <deck>/assets

The script is a one-off for the slides and no module imports it. It puts the repository
root on ``sys.path``, so it runs without an install of the package.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm, Normalize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from neurde.data.rollout.dataset import NeurdeDataset  # noqa: E402

GAMMA = 5.0 / 3.0
GREEN, ORANGE = "#007833", "#FF8200"
SPLIT_COLOR = {
    "train": GREEN,
    "val": "#2563eb",
    "test": "#7c3aed",
    "test_extrapolation": ORANGE,
}
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "figure.dpi": 160})


def load_manifest(root: Path) -> list[dict]:
    """
    Read the manifest of the dataset and keep the regimes that ran.

    Args:
        root: The data root, which holds ``compressible_mhd/random_turbulence/``.

    Returns:
        The rows of ``manifest.jsonl`` whose ``status`` is ``ok``.
    """
    path = root / "compressible_mhd" / "random_turbulence" / "manifest.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return [r for r in rows if r["status"] == "ok"]


def frames(root: Path, row: dict, tier: str) -> dict[str, np.ndarray]:
    """
    Read every observable of every recorded frame of one resolution tier.

    The last frame is the target of the last sample. The function leaves out ``time``
    and ``time_index``.

    Args:
        root: The data root.
        row: The manifest row of the regime. Its ``directory`` names the run.
        tier: The resolution tier directory, ``full``, ``128`` or ``64``.

    Returns:
        The array of each observable by name, shape ``(frames, C, x, y)``. ``C`` is the
        number of components, 1 for a scalar.
    """
    simulation = Path("compressible_mhd", "random_turbulence", row["directory"])
    dataset = NeurdeDataset(
        simulation=(simulation / "tiers" / tier).as_posix(),
        file_name="rollout.h5",
        data_dir=str(root),
        is_train=False,
        model_type="surrogate",
        pred_length=1,
        input_observables="all",
        target_observables="all",
        dtype=torch.float64,
    )
    samples = [dataset[i].input.observables for i in range(len(dataset))]
    samples.append(dataset[len(dataset) - 1].target.observables)  # the last frame
    return {
        name: np.stack(
            [s[name].numpy().reshape(-1, *s[name].shape[-2:]) for s in samples]
        )
        for name in samples[0]
        if name not in ("time", "time_index")
    }


def closest(rows: list[dict], **targets: float) -> dict:
    """
    Pick the manifest row nearest to the target values on a log scale.

    The distance is the sum over the targets of the squared difference of the natural
    logarithms.

    Args:
        rows: The manifest rows.
        **targets: A numeric manifest key and its target value, both positive.

    Returns:
        The row with the smallest distance.
    """

    def distance(row: dict) -> float:
        return sum(
            (math.log(row[key]) - math.log(value)) ** 2
            for key, value in targets.items()
        )

    return min(rows, key=distance)


def regime_numbers(f: dict[str, np.ndarray], t: int) -> dict[str, np.ndarray]:
    """
    Compute the sonic Mach number, Alfvén Mach number and plasma beta.

    This is the calculator ``mhd_regime``. The sound speed is
    ``c_s = sqrt(gamma p / rho)`` with ``gamma = 5/3``. The Alfvén speed is
    ``v_A = |B| / sqrt(rho)``. The plasma beta is ``2 p / |B|^2``.

    Args:
        f: The arrays of ``frames``, by observable name.
        t: The frame index.

    Returns:
        The fields ``sonic_mach`` (``|u| / c_s``), ``alfven_mach`` (``|u| / v_A``) and
        ``plasma_beta``, each shape ``(x, y)``.
    """
    rho, p = f["density"][t, 0], f["pressure"][t, 0]
    speed2 = (f["velocity"][t] ** 2).sum(0)
    b2 = np.maximum((f["magnetic_field"][t] ** 2).sum(0), 1e-300)
    return {
        "sonic_mach": np.sqrt(speed2 * rho / (GAMMA * p)),
        "alfven_mach": np.sqrt(speed2 * rho / b2),
        "plasma_beta": 2.0 * p / b2,
    }


def panel(
    ax: plt.Axes,
    image: np.ndarray,
    title: str,
    *,
    kind: str,
    label: str = "",
    limit: float | tuple[float, float] | None = None,
) -> None:
    """
    Draw one field on an axes with a colorbar.

    A signed field has a symmetric ``RdBu_r`` scale. The ``log`` kind has a log scale on
    viridis between the 1st and the 99th percentile of the image, and ignores ``limit``.
    Any other kind is positive and uses viridis.

    Args:
        ax: The axes to draw on.
        image: The field, shape ``(x, y)``. The panel shows it transposed with the
            origin at the lower left.
        title: The title of the axes.
        kind: ``signed``, ``log`` or any other value for a positive field.
        label: The label of the colorbar. An empty string gives none.
        limit: The fixed scale. For a signed field the half-width. For a positive field
            ``(low, high)``. None takes the scale from the data.
    """
    if kind == "signed":
        scale = limit if limit is not None else max(float(np.abs(image).max()), 1e-30)
        shown = ax.imshow(
            image.T, origin="lower", cmap="RdBu_r", norm=Normalize(-scale, scale)
        )
    elif kind == "log":
        low, high = np.percentile(image, [1, 99])
        shown = ax.imshow(
            image.T, origin="lower", cmap="viridis", norm=LogNorm(low, high)
        )
    else:
        low, high = limit if limit is not None else (None, None)
        shown = ax.imshow(image.T, origin="lower", cmap="viridis", vmin=low, vmax=high)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    colorbar = plt.colorbar(shown, ax=ax, fraction=0.046, pad=0.03)
    colorbar.ax.tick_params(labelsize=7)
    if label:
        colorbar.set_label(label, fontsize=7)


def regime_label(row: dict) -> str:
    """
    Format the Mach numbers and the plasma beta of a regime.

    Args:
        row: The manifest row of the regime.

    Returns:
        The label as mathtext.
    """
    return (
        f"$M_s$ = {row['sonic_mach']:.2f}, $M_A$ = {row['alfven_mach']:.2f}, "
        f"$\\beta$ = {row['plasma_beta']:.1f}"
    )


def figure_regime_space(rows: list[dict], out: Path) -> None:
    """
    Draw the regime space and the other parameters to ``regime_space.png``.

    The left panel plots the Alfvén Mach number against the sonic Mach number on log
    axes. It has lines of constant plasma beta and one color for each split. The right
    panel plots the cross helicity against the uniform-field share of ``B^2``. Its
    marker size grows with the peak wavenumber.

    Args:
        rows: The manifest rows.
        out: The directory to write to.
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.9))
    ms = np.logspace(math.log10(0.1), 0.0, 50)
    for beta in (0.1, 1.0, 10.0, 100.0, 1000.0):
        left.plot(ms, ms * math.sqrt(beta * GAMMA / 2.0), color="0.7", lw=0.8, zorder=0)
        y = ms[-1] * math.sqrt(beta * GAMMA / 2.0)
        if 0.4 < y < 6:
            left.text(
                0.62,
                0.62 * math.sqrt(beta * GAMMA / 2.0) * 1.12,
                f"$\\beta$={beta:g}",
                fontsize=7,
                color="0.45",
                rotation=28,
            )
    for split, color in SPLIT_COLOR.items():
        chosen = [r for r in rows if r["split"] == split]
        left.scatter(
            [r["sonic_mach"] for r in chosen],
            [r["alfven_mach"] for r in chosen],
            s=18,
            color=color,
            label=f"{split} ({len(chosen)})",
            edgecolor="white",
            linewidth=0.3,
        )
        right.scatter(
            [r["mean_field"] for r in chosen],
            [r["cross_helicity"] for r in chosen],
            s=[8 * r["k_peak"] for r in chosen],
            color=color,
            edgecolor="white",
            linewidth=0.3,
        )
    left.set(xscale="log", yscale="log", xlim=(0.12, 1.2), ylim=(0.4, 5.0))
    for axis, ticks in (
        (left.xaxis, (0.2, 0.3, 0.5, 1.0)),
        (left.yaxis, (0.5, 1.0, 2.0, 4.0)),
    ):
        axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        axis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    left.set_xlabel("sonic Mach $M_s$ (initial rms)")
    left.set_ylabel("Alfvén Mach $M_A$")
    left.set_title("regimes: $\\beta = (2/\\gamma)(M_A/M_s)^2$")
    left.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=4,
        fontsize=7,
        frameon=False,
        columnspacing=1.0,
        handletextpad=0.2,
    )
    right.set_xlabel("uniform-field share of $B^2$")
    right.set_ylabel("cross helicity")
    right.set_title("other parameters (marker size: peak wavenumber)")
    fig.tight_layout()
    fig.savefig(out / "regime_space.png", bbox_inches="tight")
    plt.close(fig)


def figure_fields(f: dict[str, np.ndarray], row: dict, t: int, out: Path) -> None:
    """
    Draw every field of one regime to two figures.

    The function writes ``fields_primary.png`` and ``fields_derived.png``. The first
    shows the density, the two velocity components, the two magnetic field components
    and the pressure. The second shows the stored derived fields and the Mach numbers
    and beta that the calculator featurizes.

    Args:
        f: The frames of the regime, by observable name.
        row: The manifest row of the regime.
        t: The frame index.
        out: The directory to write to.
    """
    primary = [
        ("density", 0, "density $\\rho$", "positive"),
        ("velocity", 0, "velocity $u_x$", "signed"),
        ("velocity", 1, "velocity $u_y$", "signed"),
        ("magnetic_field", 0, "field $B_x$", "signed"),
        ("magnetic_field", 1, "field $B_y$", "signed"),
        ("pressure", 0, "pressure $p$", "positive"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 6.3))
    for ax, (name, c, title, kind) in zip(axes.flat, primary, strict=True):
        panel(ax, f[name][t, c], title, kind=kind)
    fig.suptitle(regime_label(row) + f"   (frame {t})", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fields_primary.png", bbox_inches="tight")
    plt.close(fig)

    regime = regime_numbers(f, t)
    derived = [
        (f["temperature"][t, 0], "temperature $T = p/\\rho$", "positive", "stored"),
        (f["vorticity"][t, 0], "vorticity $\\omega$", "signed", "stored"),
        (f["dilatation"][t, 0], "dilatation $\\nabla\\cdot u$", "signed", "stored"),
        (f["current"][t, 0], "current $J$", "signed", "stored"),
        (
            f["divergence_b"][t, 0],
            "$\\nabla\\cdot B$ (physics error)",
            "signed",
            "stored",
        ),
        (regime["sonic_mach"], "sonic Mach $|u|/c_s$", "positive", "featurized"),
        (regime["alfven_mach"], "Alfvén Mach $|u|/v_A$ (log)", "log", "featurized"),
        (regime["plasma_beta"], "plasma $\\beta$ (log)", "log", "featurized"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(11.6, 5.8))
    for ax, (image, title, kind, source) in zip(axes.flat, derived, strict=True):
        panel(ax, image, title, kind=kind)
        ax.set_xlabel(source, fontsize=7, color=GREEN if source == "stored" else ORANGE)
    fig.suptitle(regime_label(row) + f"   (frame {t})", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fields_derived.png", bbox_inches="tight")
    plt.close(fig)


def figure_tiers(root: Path, row: dict, t: int, out: Path) -> None:
    """
    Draw one state at the three resolutions to ``tiers.png``.

    The figure shows the density and the x-component of the magnetic field. The tiers
    are ``full`` (256 cells a side), ``128`` and ``64``. The ``full`` tier also holds
    step 1, so the other tiers use frame ``t - 1``.

    Args:
        root: The data root.
        row: The manifest row of the regime.
        t: The frame index of the ``full`` tier.
        out: The directory to write to.
    """
    tiers = {"full": 256, "128": 128, "64": 64}
    data = {tier: frames(root, row, tier) for tier in tiers}
    names = [
        ("density", 0, "density $\\rho$", "positive"),
        ("magnetic_field", 0, "field $B_x$", "signed"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(9.0, 5.9))
    for i, (name, c, title, kind) in enumerate(names):
        for j, (tier, size) in enumerate(tiers.items()):
            frame = t if tier == "full" else t - 1  # the full tier also holds step 1
            panel(
                axes[i, j],
                data[tier][name][frame, c],
                f"{title}, {size}$^2$",
                kind=kind,
            )
    fig.suptitle(regime_label(row) + "   (same state, box-filtered)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "tiers.png", bbox_inches="tight")
    plt.close(fig)


def figure_regimes(root: Path, rows: list[dict], out: Path, t: int) -> None:
    """
    Draw three regimes side by side to ``regimes.png``.

    The regimes are the lowest plasma beta, the highest plasma beta and the highest
    sonic Mach number. Each column shows the density, the magnitude of the magnetic
    field and the current.

    Args:
        root: The data root.
        rows: The manifest rows.
        out: The directory to write to.
        t: The frame index.
    """
    picks = [
        ("low $\\beta$", min(rows, key=lambda r: r["plasma_beta"])),
        ("high $\\beta$", max(rows, key=lambda r: r["plasma_beta"])),
        ("fast", max(rows, key=lambda r: r["sonic_mach"])),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(9.6, 8.6))
    for j, (label, row) in enumerate(picks):
        f = frames(root, row, "full")
        panel(axes[0, j], f["density"][t, 0], "density $\\rho$", kind="positive")
        bmag = np.sqrt((f["magnetic_field"][t] ** 2).sum(0))
        panel(axes[1, j], bmag, "field magnitude $|B|$", kind="positive")
        panel(axes[2, j], f["current"][t, 0], "current $J$", kind="signed")
        axes[0, j].set_title(
            f"{label}: {regime_label(row)}\n density $\\rho$", fontsize=8
        )
    fig.tight_layout()
    fig.savefig(out / "regimes.png", bbox_inches="tight")
    plt.close(fig)


def figure_evolution(f: dict[str, np.ndarray], row: dict, out: Path) -> None:
    """
    Draw the decay of one flow to ``evolution.png`` and ``energy.png``.

    The first figure shows the density and the current at frames 0, 8, 24 and the last,
    with one scale along each row. The second plots the spatial mean of the kinetic and
    the magnetic energy density over the frames, each divided by its first value.

    Args:
        f: The frames of the regime, by observable name.
        row: The manifest row of the regime.
        out: The directory to write to.
    """
    times = [0, 8, 24, len(f["density"]) - 1]
    fig, axes = plt.subplots(2, 4, figsize=(11.6, 5.8))
    density_range = (
        min(float(f["density"][t, 0].min()) for t in times),
        max(float(f["density"][t, 0].max()) for t in times),
    )
    current_scale = max(float(np.abs(f["current"][t, 0]).max()) for t in times)
    for j, t in enumerate(times):
        step = "step 1" if t == 0 else f"frame {t}"
        panel(
            axes[0, j],
            f["density"][t, 0],
            f"density $\\rho$, {step}",
            kind="positive",
            limit=density_range,
        )
        panel(
            axes[1, j],
            f["current"][t, 0],
            f"current $J$, {step}",
            kind="signed",
            limit=current_scale,
        )
    fig.suptitle(
        regime_label(row) + "   (one eddy turnover; one scale along each row)",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out / "evolution.png", bbox_inches="tight")
    plt.close(fig)

    energy = np.stack(
        [
            (0.5 * f["density"][:, 0] * (f["velocity"] ** 2).sum(1)).mean(axis=(1, 2)),
            (0.5 * (f["magnetic_field"] ** 2).sum(1)).mean(axis=(1, 2)),
        ]
    )
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.plot(energy[0] / energy[0, 0], color=GREEN, label="kinetic")
    ax.plot(energy[1] / energy[1, 0], color=ORANGE, label="magnetic")
    ax.set_xlabel("frame")
    ax.set_ylabel("energy / first frame")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "energy.png", bbox_inches="tight")
    plt.close(fig)


def summarize(root: Path, rows: list[dict], out: Path) -> None:
    """
    Write the numbers for the slides to ``summary.json`` and print them.

    The summary holds the counts and the ranges (minimum, median and maximum) of the
    regime parameters. It holds the sizes of the rollout files of each tier in MB. It
    also holds the ratio of the last to the first kinetic and magnetic energy of each
    flow. Frame 0 is step 1, so the ratio compares the last frame with a state that
    hardly differs from the initial one.

    Args:
        root: The data root.
        rows: The manifest rows.
        out: The directory to write to.
    """
    base = root / "compressible_mhd" / "random_turbulence"
    kinetic, magnetic, sizes = [], [], {"full": [], "128": [], "64": []}
    for row in rows:
        for tier in sizes:
            sizes[tier].append(
                os.path.getsize(base / row["directory"] / "tiers" / tier / "rollout.h5")
                / 1e6
            )
        f = frames(root, row, "full")
        ke = 0.5 * f["density"][:, 0] * (f["velocity"] ** 2).sum(1)
        me = 0.5 * (f["magnetic_field"] ** 2).sum(1)
        kinetic.append(float(ke[-1].mean() / ke[0].mean()))
        magnetic.append(float(me[-1].mean() / me[0].mean()))
        # frame 0 is step 1 (the state hardly differs from the initial one)

    def spread(values: list[float]) -> dict[str, float]:
        return {
            k: float(v)
            for k, v in zip(
                ("min", "median", "max"),
                np.percentile(values, [0, 50, 100]),
                strict=True,
            )
        }

    summary = {
        "regimes": len(rows),
        "splits": {s: sum(r["split"] == s for r in rows) for s in SPLIT_COLOR},
        "sonic_mach": spread([r["sonic_mach"] for r in rows]),
        "alfven_mach": spread([r["alfven_mach"] for r in rows]),
        "plasma_beta": spread([r["plasma_beta"] for r in rows]),
        "relaxation_excess": spread([r["relaxation_excess"] for r in rows]),
        "steps": spread([r["steps"] for r in rows]),
        "wall_seconds": spread([r["wall_seconds"] for r in rows]),
        "size_mb_mean": {t: float(np.mean(v)) for t, v in sizes.items()},
        "size_gb_total": float(sum(sum(v) for v in sizes.values()) / 1e3),
        "kinetic_energy_last_over_first": spread(kinetic),
        "magnetic_energy_last_over_first": spread(magnetic),
        "magnetic_energy_last_over_first_weak_field": spread(
            [m for m, r in zip(magnetic, rows, strict=True) if r["alfven_mach"] > 2.5]
        ),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


def main() -> None:
    """
    Read the manifest and draw every figure.

    The main regime is the row closest to a sonic Mach number of 0.5 and an Alfvén Mach
    number of 1.5. The options are ``--root`` (default ``datasets``), ``--out``
    (required) and ``--frame`` (default 12), the frame of the fields, tiers and regimes
    figures.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="datasets")
    parser.add_argument("--out", required=True)
    parser.add_argument("--frame", type=int, default=12)
    args = parser.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_manifest(root)
    print(f"{len(rows)} regimes ok")
    figure_regime_space(rows, out)
    main_row = closest(rows, sonic_mach=0.5, alfven_mach=1.5)
    f = frames(root, main_row, "full")
    figure_fields(f, main_row, args.frame, out)
    figure_tiers(root, main_row, args.frame, out)
    figure_evolution(f, main_row, out)
    figure_regimes(root, rows, out, args.frame)
    summarize(root, rows, out)
    print(
        "main regime",
        {
            k: main_row[k]
            for k in (
                "index",
                "sonic_mach",
                "alfven_mach",
                "plasma_beta",
                "split",
                "directory",
            )
        },
    )


if __name__ == "__main__":
    os.environ.setdefault("WANDB_MODE", "disabled")
    main()
