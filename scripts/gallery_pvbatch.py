# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
r"""
Draw the Q-criterion surfaces of a periodic 3-D box, one picture a frame, with ParaView.

The script reads the files that ``scripts/gallery_q3d.py`` wrote. It runs under ``pvbatch``
and not under the Python of the project, because it imports ParaView.

    pvbatch --force-offscreen-rendering scripts/gallery_pvbatch.py Q3D_DIR OUT_DIR \\
        [--level 0.03] [--last-frame N] [--ref-frame N]

The surface of a frame lies where Q is ``--level`` times the maximum of Q in that frame, so
the surface keeps its density while the flow decays. The color is the vorticity magnitude,
from zero to 0.55 of its maximum in the frame. The colors therefore show the shape of the
vorticity and not its decay. The caption gives the time.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from paraview.simple import (
    ColorBy,
    Contour,
    CreateRenderView,
    GetColorTransferFunction,
    Outline,
    Render,
    SaveScreenshot,
    Show,
    Text,
    TrivialProducer,
)
from vtkmodules.util import numpy_support
from vtkmodules.vtkCommonDataModel import vtkImageData

TOP_FRACTION = 0.55
"""The fraction of the maximum vorticity in a frame that takes the brightest color."""

INFERNO = [
    (0.0, 0.001, 0.0, 0.014),
    (0.15, 0.12, 0.047, 0.28),
    (0.3, 0.34, 0.06, 0.43),
    (0.5, 0.66, 0.16, 0.37),
    (0.7, 0.93, 0.41, 0.18),
    (0.85, 0.98, 0.7, 0.04),
    (1.0, 0.99, 1.0, 0.64),
]
"""Seven points of the inferno colormap, as (position, red, green, blue)."""


def image(directory: Path, frame: int) -> tuple[vtkImageData, float, float]:
    """
    Load a frame as a VTK image of unit side.

    Args:
        directory: The directory of ``gallery_q3d.py`` files.
        frame: The frame number.

    Returns:
        The image, with the arrays ``Q`` and ``wmag`` on its points, the maximum of Q and the
        maximum of the vorticity magnitude.
    """
    q = np.load(directory / f"Q_{frame:05d}.npy")
    w = np.load(directory / f"W_{frame:05d}.npy")
    nx, ny, nz = q.shape
    img = vtkImageData()
    # VTK takes the fastest axis of the array as its first index, which is the last one here.
    img.SetDimensions(nz, ny, nx)
    img.SetSpacing(1.0 / nx, 1.0 / nx, 1.0 / nx)
    for name, values in (("Q", q), ("wmag", w)):
        array = numpy_support.numpy_to_vtk(
            np.ascontiguousarray(values).ravel(), deep=True
        )
        array.SetName(name)
        img.GetPointData().AddArray(array)
    img.GetPointData().SetActiveScalars("Q")
    return img, float(q.max()), float(w.max())


def main() -> None:
    """
    Render the frames that the command line asks for to ``OUT_DIR/f<n>.png``.

    The function reads ``sys.argv`` because ``pvbatch`` passes the arguments of the script
    through it.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("q3d", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--level", type=float, default=0.03)
    parser.add_argument("--last-frame", type=int, default=None)
    parser.add_argument(
        "--ref-frame", type=int, default=None, help="draw this frame alone"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.q3d / "meta.json").read_text())
    last = meta["frames"] - 1 if args.last_frame is None else args.last_frame
    frames = [args.ref_frame] if args.ref_frame is not None else range(last + 1)

    producer = TrivialProducer(registrationName="frame")
    producer.GetClientSideObject().SetOutput(image(args.q3d, frames[0])[0])
    contour = Contour(Input=producer)
    contour.ContourBy = ["POINTS", "Q"]
    contour.ComputeScalars = 0
    contour.PointMergeMethod = "Uniform Binning"

    view = CreateRenderView()
    view.ViewSize = [1280, 1280]
    view.UseColorPaletteForBackground = 0
    view.Background = [0.03, 0.03, 0.05]
    view.OrientationAxesVisibility = 0
    display = Show(contour, view)
    ColorBy(display, ("POINTS", "wmag"))
    display.SetScalarBarVisibility(view, False)
    lut = GetColorTransferFunction("wmag")
    lut.ColorSpace = "RGB"
    box = Show(Outline(Input=producer), view)
    box.DiffuseColor = box.AmbientColor = [0.55, 0.55, 0.62]
    text = Text(Text="")
    caption = Show(text, view)
    caption.FontSize = 28
    caption.WindowLocation = "Lower Left Corner"
    caption.Color = [1.0, 1.0, 1.0]
    view.CameraPosition = [2.1, 1.7, 1.5]
    view.CameraFocalPoint = [0.5, 0.5, 0.5]
    view.CameraViewUp = [0.0, 0.0, 1.0]
    view.CameraViewAngle = 32

    for frame in frames:
        img, q_max, w_max = image(args.q3d, frame)
        producer.GetClientSideObject().SetOutput(img)
        contour.Isosurfaces = [args.level * q_max]
        producer.MarkModified(producer)
        lut.RGBPoints = [
            value
            for position, red, green, blue in INFERNO
            for value in (position * TOP_FRACTION * w_max, red, green, blue)
        ]
        text.Text = f" t / t_c = {meta['times'][frame]:.2f}"
        Render(view)
        SaveScreenshot(
            str(args.out / f"f{frame:05d}.png"), view, ImageResolution=[1280, 1280]
        )
        if frame % 20 == 0:
            print(f"frame {frame} of {meta['frames']}", flush=True)


if __name__ == "__main__":
    main()
