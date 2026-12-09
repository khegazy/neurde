# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
r"""
Render a 2-D rollout as a showcase image or video, in one panel or several.

A panel is a view of the rollout: a recorded field, a quantity of its velocity (vorticity,
divergence, the Q-criterion), or a Schlieren-like picture of the gradient of a field. The
limits of a view are fixed over the whole rollout, from a sample of its frames, so a video
does not flicker. The obstacle of each frame is painted where that frame had it
(``geometry/history``). The file is a script and not part of the package, because a
showcase wants choices (colormaps, crops, where to stop) that a library should not make.

    python scripts/gallery_render.py ROLLOUT.h5 --out DIR --name cylinder \
        --view schlieren:density --view field:mach@inferno#0,2^1 \
        --png 0.5 --png 1.0 --video --crop 100,900,0,400

A view is ``kind[:field][@colormap][#lo,hi][^level,level]``:

* ``field:density`` draws a recorded observable (``field:velocity.0`` is its first
  component), and ``field:mach@inferno#0,2`` fixes the colormap and the limits.
* ``vorticity`` draws ``d(uy)/dx - d(ux)/dy`` of the velocity, and ``divergence`` draws
  ``d(ux)/dx + d(uy)/dy``, which is negative in a compression (a shock) and positive in an
  expansion.
* ``q`` draws the Q-criterion, ``(|Omega|^2 - |S|^2) / 2``, with ``S`` and ``Omega`` the
  symmetric and antisymmetric parts of the velocity gradient. It is positive where rotation
  wins over strain (a vortex core) and negative in a shear layer or a shock. A colormap
  that is not diverging (``q@magma``) draws the positive part alone. It suits a flow of
  low Mach number with vortices (a shear layer). The shocks of a compressible flow, and the
  sound that a moving wall makes, are strain that outweighs the vortices, so there the
  vorticity is the cleaner view.
* ``schlieren:density`` draws ``1 - (|grad density| / reference)^gamma`` in grey, so a
  shock is a dark line on a light ground. ``--invert`` makes it a bright line on a dark
  one. The reference is a high percentile of ``|grad|`` over the sample frames.
* ``gradient:density`` draws ``|grad density|`` itself.
* ``^1`` or ``^0.5,1,1.5`` draws iso-lines of the view's own values over it
  (``field:mach@inferno^1`` is the sonic line of a flow). The color is ``--line-color``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from neurde.io.rollout.read.grouped import GroupedRolloutReader
from neurde.viz.figures.scale import is_signed
from neurde.viz.rollout.context import (
    RolloutVizContext,
    display_coordinates,
    display_geometry,
    load_rollout_context,
    read_plot_time_axis,
    read_viz_slab,
)
from neurde.viz.rollout.fields import TIME_CONVECTION_LABEL, gradient_magnitude
from neurde.viz.video import IncrementalVideoWriter
from PIL import Image, ImageColor, ImageDraw, ImageFont

SAMPLE_FRAMES = 16
"""The frames of a rollout that fix the limits of a view."""

SCHLIEREN_PERCENTILE = 99.5
"""The percentile of ``|grad|`` that a Schlieren view draws as fully dark."""

DIVERGING = frozenset({"RdBu_r", "RdBu", "coolwarm", "seismic", "bwr", "PiYG", "BrBG"})
"""The colormaps that put the middle of the scale at a neutral color."""

VELOCITY_KINDS = frozenset({"vorticity", "divergence", "q"})
"""The views made from the velocity gradient, which carry both signs."""

SOLID = (70, 70, 74)
"""The color of the cells that an obstacle holds."""


@dataclass(frozen=True)
class View:
    """
    One panel: what it shows and how it is colored.

    Args:
        kind: ``field``, ``vorticity``, ``divergence``, ``q``, ``schlieren`` or
            ``gradient``.
        field: The observable, with ``.<channel>`` for a component of a vector.
        cmap: The matplotlib colormap, or ``None`` for the default of the kind.
        limits: The fixed ``(lo, hi)`` of the color scale, or ``None`` to take them
            from the sample frames.
        lines: The values at which iso-lines of the view are drawn over it.
    """

    kind: str
    field: str
    cmap: str | None
    limits: tuple[float, float] | None
    lines: tuple[float, ...]


def parse_view(spec: str) -> View:
    """
    Read a view from its ``kind[:field][@colormap][#lo,hi][^level,level]`` text.

    Args:
        spec: The text of the view.

    Returns:
        The view.

    Raises:
        ValueError: If the kind is unknown or the field is missing for a kind that
            needs one.
    """
    lines: tuple[float, ...] = ()
    if "^" in spec:
        spec, levels = spec.split("^", 1)
        lines = tuple(float(level) for level in levels.split(","))
    limits: tuple[float, float] | None = None
    if "#" in spec:
        spec, bounds = spec.split("#", 1)
        lo, hi = bounds.split(",")
        limits = (float(lo), float(hi))
    cmap: str | None = None
    if "@" in spec:
        spec, cmap = spec.split("@", 1)
    kind, _, field = spec.partition(":")
    if kind not in {"field", "schlieren", "gradient", *VELOCITY_KINDS}:
        raise ValueError(f"unknown view kind {kind!r} in {spec!r}")
    if kind not in VELOCITY_KINDS and not field:
        raise ValueError(f"the {kind} view needs a field: {kind}:<field>")
    return View(kind=kind, field=field, cmap=cmap, limits=limits, lines=lines)


def compute(
    view: View, reader: GroupedRolloutReader, ctx: RolloutVizContext, slot: int
) -> np.ndarray:
    """
    Compute what a view shows at one frame.

    Args:
        view: The view.
        reader: The open reader of the rollout.
        ctx: The context of the rollout.
        slot: The time slot of the frame.

    Returns:
        The values in the display order ``(ny, nx)``, ``NaN`` where an obstacle is.
    """
    y, x = display_coordinates(ctx)

    def slab(name: str, *, masked: bool = True) -> np.ndarray:
        observable, _, channel = name.partition(".")
        return read_viz_slab(
            reader,
            observable,
            slot,
            ctx,
            channel=int(channel) if channel else 0,
            mask_inactive=masked,
        )

    if view.kind in VELOCITY_KINDS:
        # The derivative reads the velocity inside the obstacle, which a no-slip wall
        # holds at rest, so the obstacle is blanked after it and not before: a NaN
        # inside would blank one more cell around it.
        ux_, uy_ = slab("velocity.0", masked=False), slab("velocity.1", masked=False)
        dux_dx, dux_dy = np.gradient(ux_, x, axis=1), np.gradient(ux_, y, axis=0)
        duy_dx, duy_dy = np.gradient(uy_, x, axis=1), np.gradient(uy_, y, axis=0)
        match view.kind:
            case "vorticity":
                derived = duy_dx - dux_dy
            case "divergence":
                derived = dux_dx + duy_dy
            case _:
                shear = 0.5 * (dux_dy + duy_dx)
                spin = 0.5 * (duy_dx - dux_dy)
                derived = spin**2 - 0.5 * (dux_dx**2 + duy_dy**2) - shear**2
        return np.where(display_geometry(ctx, slot).fluid != 0, derived, np.nan)
    values = slab(view.field)
    if view.kind in {"schlieren", "gradient"}:
        return gradient_magnitude(values, (y, x))
    return values


def limits_of(view: View, samples: Sequence[np.ndarray]) -> tuple[float, float]:
    """
    Fix the color scale of a view from sample frames.

    A view of the velocity gradient or of a signed field is symmetric about zero, and a
    field drawn with a diverging colormap is symmetric about its median, which is the
    ambient state of a wave. The Q-criterion drawn with another colormap runs from zero to
    a high percentile of its positive part. A Schlieren or gradient view runs from zero to a
    high percentile of the magnitude. Any other view runs between two percentiles.

    Args:
        view: The view.
        samples: The values of the view at the sample frames.

    Returns:
        The ``(lo, hi)`` of the scale.
    """
    if view.limits is not None:
        return view.limits
    values = np.concatenate([s[np.isfinite(s)] for s in samples])
    if view.kind in {"schlieren", "gradient"}:
        return 0.0, float(np.percentile(values, SCHLIEREN_PERCENTILE))
    if view.kind == "q" and view.cmap not in DIVERGING | {None}:
        return 0.0, float(np.percentile(values[values > 0.0], 99.5))
    if view.kind in VELOCITY_KINDS or is_signed(view.field.partition(".")[0], None):
        bound = float(np.percentile(np.abs(values), 99.5))
        return -bound, bound
    if view.cmap in DIVERGING:
        centre = float(np.median(values))
        bound = float(np.percentile(np.abs(values - centre), 99.5))
        return centre - bound, centre + bound
    return float(np.percentile(values, 0.5)), float(np.percentile(values, 99.5))


def color(
    view: View,
    values: np.ndarray,
    limits: tuple[float, float],
    *,
    gamma: float,
    invert: bool,
) -> np.ndarray:
    """
    Map the values of a view to RGB.

    Args:
        view: The view.
        values: The values, ``NaN`` in an obstacle.
        limits: The ``(lo, hi)`` of the color scale.
        gamma: The exponent of a Schlieren view. Below 1 it brings out weak gradients.
        invert: Whether a Schlieren view is bright on a dark ground.

    Returns:
        A ``uint8`` image ``(ny, nx, 3)``, the obstacle in :data:`SOLID`.
    """
    lo, hi = limits
    unit = np.clip((values - lo) / (hi - lo), 0.0, 1.0)
    if view.kind == "schlieren":
        shade = unit**gamma if invert else 1.0 - unit**gamma
        grey = np.repeat(shade[..., None], 3, axis=-1)
        rgb = grey if view.cmap is None else colormaps[view.cmap](shade)[..., :3]
    else:
        default = {"gradient": "magma"}.get(
            view.kind,
            "RdBu_r" if view.kind in VELOCITY_KINDS or lo == -hi else "viridis",
        )
        rgb = colormaps[view.cmap or default](unit)[..., :3]
    image = (np.nan_to_num(rgb) * 255.0).astype(np.uint8)
    image[np.isnan(values)] = SOLID
    return image


def draw_lines(
    panel: np.ndarray,
    values: np.ndarray,
    levels: Sequence[float],
    rgb: tuple[int, int, int],
    thickness: int,
) -> np.ndarray:
    """
    Draw the iso-lines of *values* over a panel.

    The values are taken to the resolution of the panel, so a line is as thin as a pixel
    and does not follow the cell edges. A line does not run along an obstacle, where the
    values are ``NaN``.

    Args:
        panel: The panel, ``uint8`` ``(h, w, 3)``.
        values: The values of the view in the display order of the panel, ``(ny, nx)``.
        levels: The values at which a line is drawn.
        rgb: The color of the lines.
        thickness: The width of a line in pixels.

    Returns:
        The panel with the lines on it.
    """
    height, width = panel.shape[:2]
    fine = np.asarray(
        Image.fromarray(values.astype(np.float32)).resize(
            (width, height), Image.Resampling.BILINEAR
        )
    )
    valid = np.isfinite(fine)
    on_line = np.zeros(fine.shape, dtype=bool)
    for level in levels:
        above = fine > level
        across_x = (above[:, 1:] != above[:, :-1]) & valid[:, 1:] & valid[:, :-1]
        across_y = (above[1:] != above[:-1]) & valid[1:] & valid[:-1]
        on_line[:, 1:] |= across_x
        on_line[1:] |= across_y
    for shift in range(1, thickness):
        on_line[:, shift:] |= on_line[:, :-shift]
        on_line[shift:] |= on_line[:-shift]
    out = panel.copy()
    out[on_line] = rgb
    return out


def thin_walls(ctx: RolloutVizContext, slot: int) -> np.ndarray | None:
    """
    The cells of the walls that hold no solid cell, in the display order.

    A wall that sits on the links between two rows of cells (a ``RigidWall``) leaves the
    solid mask empty, and the file records it as a surface layer instead. The layers of
    the domain faces lie on the edge of the grid and are not walls.

    Args:
        ctx: The context of the rollout.
        slot: The time slot of the frame.

    Returns:
        The mask of the wall cells, or ``None`` when the frame has solid cells (drawn as
        they are) or no such layer.
    """
    geometry = display_geometry(ctx, slot)
    if geometry.solid.any():
        return None
    walls = [
        layer.mask.astype(bool)
        for layer in geometry.overlays
        if layer.mask[1:-1, 1:-1].any()
    ]
    return np.logical_or.reduce(walls) if walls else None


def caption(image: Image.Image, text: str) -> None:
    """
    Write a line of text at the lower left of an image, in white with a dark outline.

    Args:
        image: The image to write on. The function changes it.
        text: The line of text.

    Returns:
        ``None``. The text is on *image*.
    """  # noqa: DOC202
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=max(14, image.width // 38))
    margin = image.width // 90
    draw.text(
        (margin, image.height - margin),
        text,
        font=font,
        fill=(255, 255, 255),
        anchor="ls",
        stroke_width=2,
        stroke_fill=(0, 0, 0),
    )


def frame_slots(
    reader: GroupedRolloutReader, stride: int, limit: int | None, until: float
) -> list[int]:
    """
    The recorded slots of the rollout, every *stride*-th, at most *limit* of them.

    Only the first fraction *until* of the run is kept, for a run whose end is past
    what is worth showing (a blast that has left the box).

    Args:
        reader: The open reader of the rollout.
        stride: The step between the slots.
        limit: The most slots to return, or ``None`` for no limit.
        until: The fraction of the recorded slots to start from.

    Returns:
        The slots, ascending, thinned evenly when there are more than *limit*.
    """
    slots = reader.recorded_slots().tolist()
    slots = slots[: max(1, round(until * len(slots)))][:: max(1, stride)]
    if limit is not None and len(slots) > limit:
        keep = np.linspace(0, len(slots) - 1, limit).round().astype(int)
        slots = [slots[i] for i in keep]
    return slots


def main(argv: Sequence[str] | None = None) -> None:
    """
    Render the images and the video that the command line asks for.

    Args:
        argv: The command line without the program name, or ``None`` for ``sys.argv``.

    Returns:
        ``None``. The files are in the ``--out`` directory.
    """  # noqa: DOC202
    parser = argparse.ArgumentParser(
        description="Render a rollout as a showcase image or video."
    )
    parser.add_argument("rollout", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument(
        "--view", action="append", required=True, help="see the module doc"
    )
    parser.add_argument(
        "--png", action="append", type=float, default=[], help="a fraction of the run"
    )
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument(
        "--until", type=float, default=1.0, help="the first fraction of the run"
    )
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--width", type=int, default=1280, help="pixels across a panel")
    parser.add_argument("--layout", default=None, help="ROWSxCOLS, default one column")
    parser.add_argument("--crop", default=None, help="x0,x1,y0,y1 in cells")
    parser.add_argument("--gamma", type=float, default=0.5, help="of a Schlieren view")
    parser.add_argument(
        "--invert", action="store_true", help="a Schlieren view on a dark ground"
    )
    parser.add_argument(
        "--line-color", default="white", help="of the iso-lines of a view"
    )
    parser.add_argument("--title", default=None)
    args = parser.parse_args(argv)

    views = [parse_view(spec) for spec in args.view]
    rows, cols = (
        (len(views), 1)
        if args.layout is None
        else tuple(int(n) for n in args.layout.lower().split("x"))
    )
    window = None if args.crop is None else tuple(int(n) for n in args.crop.split(","))
    args.out.mkdir(parents=True, exist_ok=True)

    with GroupedRolloutReader.open(args.rollout) as reader:
        ctx = load_rollout_context(reader)
        slots = frame_slots(reader, args.stride, args.max_frames, args.until)
        times, time_label = read_plot_time_axis(reader)
        line_rgb = ImageColor.getcolor(args.line_color, "RGB")
        assert isinstance(line_rgb, tuple) and len(line_rgb) == 3
        plain_time_label = (
            "t / t_c" if time_label == TIME_CONVECTION_LABEL else time_label
        )

        def cropped(values: np.ndarray) -> np.ndarray:
            if window is None:
                return values
            x0, x1, y0, y1 = window
            return values[y0:y1, x0:x1]

        picks = np.linspace(0, len(slots) - 1, SAMPLE_FRAMES).round().astype(int)
        limits = [
            limits_of(
                view,
                [cropped(compute(view, reader, ctx, slots[i])) for i in picks],
            )
            for view in views
        ]
        print(
            "limits:",
            {
                v.kind + ":" + v.field: tuple(round(x, 4) for x in lim)
                for v, lim in zip(views, limits, strict=True)
            },
        )

        def render(slot: int) -> np.ndarray:
            panels = []
            for view, lim in zip(views, limits, strict=True):
                values = cropped(compute(view, reader, ctx, slot))
                rgb = color(
                    view,
                    values,
                    lim,
                    gamma=args.gamma,
                    invert=args.invert,
                )
                walls = thin_walls(ctx, slot)
                if walls is not None:
                    rgb[cropped(walls)] = SOLID
                rgb = rgb[::-1]
                height = round(args.width * rgb.shape[0] / rgb.shape[1] / 2) * 2
                panel = Image.fromarray(rgb).resize(
                    (args.width, height), Image.Resampling.BICUBIC
                )
                if view.lines:
                    panel = Image.fromarray(
                        draw_lines(
                            np.asarray(panel),
                            values[::-1],
                            view.lines,
                            line_rgb,
                            max(1, args.width // 800),
                        )
                    )
                panels.append(panel)
            sheet = Image.new(
                "RGB",
                (args.width * cols, max(p.height for p in panels) * rows),
            )
            for k, panel in enumerate(panels):
                sheet.paste(
                    panel, ((k % cols) * args.width, (k // cols) * panels[0].height)
                )
            label = f"{plain_time_label} = {times[slot]:.2f}"
            caption(sheet, label if args.title is None else f"{args.title}   {label}")
            return np.asarray(sheet)

        for fraction in args.png:
            slot = slots[min(len(slots) - 1, round(fraction * (len(slots) - 1)))]
            path = args.out / f"{args.name}_{fraction:.2f}.png"
            Image.fromarray(render(slot)).save(path)
            print("wrote", path)
        if args.video:
            path = args.out / f"{args.name}.mp4"
            with IncrementalVideoWriter(path, fps=args.fps) as writer:
                for i, slot in enumerate(slots, start=1):
                    writer.append(render(slot))
                    if i % 50 == 0:
                        print(f"frame {i}/{len(slots)}", flush=True)
            print("wrote", path)


if __name__ == "__main__":
    main()
