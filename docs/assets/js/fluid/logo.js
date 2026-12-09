// Copyright (c) 2025-2026 The Neurde authors
// SPDX-License-Identifier: Apache-2.0
// The project logo as pictures for the demo: the backdrop under the flow, and the masks of
// the solid cells that the flow goes around.
//
// The drawing is ``assets/logo.svg``: a grey lattice with a teal N inside it and a word below.
// The N and the lattice are keyed out of a raster by colour, so the masks follow the drawing.

const LOGO_BACKGROUND = "#13161a"; // the background of logo.svg
const LOGO_SIZE = [360, 430]; // the drawing, in its own units
const LOGO_CENTRE = 215; // the middle of its height
const WORDMARK_Y = 320; // rows of the drawing below this are the wordmark, not the lattice
const SUPERSAMPLE = 4; // subpixels along each axis of a cell when the logo is rasterised

export async function loadLogo(url) {
  const image = new Image();
  image.src = url;
  await image.decode();
  return image;
}

// Paint the whole logo into a canvas of ``width`` by ``height`` pixels.
//
// The canvas starts at cell ``originX`` of the grid and spans its full height. ``pixels`` is the
// number of pixels of one cell, so the same call fills a mask at some pixels for each cell and
// the display texture at the pixel density of the canvas. The logo stands at ``cfg.logoX`` of
// the visible window ``view``, whatever part of the grid the canvas shows.
export function paintLogo(image, width, height, pixels, grid, view, originX, cfg) {
  const canvas = new OffscreenCanvas(width, height);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = LOGO_BACKGROUND;
  ctx.fillRect(0, 0, width, height);
  const scale = (cfg.logoFit * grid.ny) / LOGO_SIZE[1]; // cells of one unit of the drawing
  const cx = view.x0 + cfg.logoX * (view.x1 - view.x0);
  ctx.drawImage(image, (cx - (LOGO_SIZE[0] / 2) * scale - originX) * pixels, (grid.ny / 2 - LOGO_CENTRE * scale) * pixels, LOGO_SIZE[0] * scale * pixels, LOGO_SIZE[1] * scale * pixels);
  return { canvas, ctx, scale };
}

// Grow a mask of nx by ny cells by ``radius`` cells.
function dilate(mask, nx, ny, radius) {
  if (radius <= 0) return mask;
  const out = new Uint8Array(nx * ny);
  const r = Math.ceil(radius);
  for (let y = 0; y < ny; y++) {
    for (let x = 0; x < nx; x++) {
      let hit = 0;
      for (let dy = -r; dy <= r && !hit; dy++) {
        for (let dx = -r; dx <= r; dx++) {
          const yy = y + dy;
          const xx = x + dx;
          if (dx * dx + dy * dy <= radius * radius && yy >= 0 && yy < ny && xx >= 0 && xx < nx && mask[yy * nx + xx]) {
            hit = 1;
            break;
          }
        }
      }
      out[y * nx + x] = hit;
    }
  }
  return out;
}

// The cells of the N and of the lattice, as 0/1 masks of nx by ny, keyed from the logo by colour.
//
// The N is teal. The lattice is the grey of the drawing above the wordmark. A cell belongs to a
// part when any of its subpixels does, so a line thinner than a cell is not lost. Each mask is
// then grown by ``cfg.nGrow`` or ``cfg.latticeGrow`` cells.
export function logoMasks(image, grid, view, cfg) {
  const { nx, ny } = grid;
  const ss = SUPERSAMPLE;
  const { ctx, scale } = paintLogo(image, nx * ss, ny * ss, ss, grid, view, 0, cfg);
  const rgba = ctx.getImageData(0, 0, nx * ss, ny * ss).data;
  const wordmarkRow = (ny / 2 + (WORDMARK_Y - LOGO_CENTRE) * scale) * ss;
  const n = new Uint8Array(nx * ny);
  const lattice = new Uint8Array(nx * ny);
  for (let y = 0; y < ny * ss; y++) {
    for (let x = 0; x < nx * ss; x++) {
      const i = 4 * (y * nx * ss + x);
      const r = rgba[i];
      const g = rgba[i + 1];
      const cell = Math.floor(y / ss) * nx + Math.floor(x / ss);
      if (g > 100 && g - r > 40) n[cell] = 1;
      else if (r > 32 && y < wordmarkRow) lattice[cell] = 1;
    }
  }
  return { n: dilate(n, nx, ny, cfg.nGrow), lattice: dilate(lattice, nx, ny, cfg.latticeGrow) };
}
