// Copyright (c) 2025-2026 The Neurde authors
// SPDX-License-Identifier: Apache-2.0
// The scenes of the hero demo: what is simulated, and how it is seen.
//
// A scene names a lattice (the shader ``lbm_<lattice>.wgsl``), a view (``view-<view>.js``), the
// axis that the flow runs along, and its own knobs. ``startFluidLogo`` layers the knobs: ``BASE``,
// then the scene's ``defaults``, then a preset of the scene, then the options of the page.
// A page picks a scene with ``data-scene`` on its ``#hero-container``.

export const LATTICES = {
  d2q9: { q: 9, workgroup: [16, 16, 1] },
  d3q19: { q: 19, workgroup: [8, 8, 4] },
};

// The knobs that every scene has.
export const BASE = {
  logoFit: 0.94, // height of the whole logo as a fraction of the grid height
  logoX: 0.5, // centre of the logo as a fraction of the visible width
  nGrow: 1, // cells that the strokes of the N are grown by
  latticeGrow: 0, // cells that the lines of the lattice are grown by
  magic: 0.25, // free parameter of the two-relaxation-time operator
  outletAnchor: 0.01, // share of its density deviation that the outflow plane removes
  rampSteps: 1500, // steps over which the inflow rises from rest
  pulse: 0, // relative amplitude of the inflow pulse, 0 for a steady inflow
  pulsePeriod: 600, // steps of one pulse
  sweep: 0, // cells that the plane drifts away from the plate, 0 for a fixed plane
  sweepPeriod: 3000, // steps of one trip out and back
  stir: true, // the pointer pushes the fluid
  pointerRadius: 8, // cells
  pointerDepth: 8, // cells along z
  pointerGain: 0.00005, // lattice force per pixel of pointer motion in one frame
  pointerLimit: 0.0005, // lattice force, bounded so the density stays within 2 %
  dragGain: 0, // drag along the flow per pixel of pointer motion in one frame
  dragLimit: 0, // drag along the flow, bounded
};

// The logo as a plate across a head-on flow: the N alone, or the N and the lattice. The
// slice view shows one plane behind the plate. The presets give the viscosity and speed
// that keep f32 stable behind each plate, with the Smagorinsky term holding the flow near
// tau = 1/2.
const plate = {
  lattice: "d3q19",
  view: "slice",
  flowAxis: 2,
  defaults: {
    gridHeight: 128, // cells along y; the width follows the aspect of the canvas
    maxWidth: 512,
    depth: 44, // cells along the flow
    sponge: 8, // viscous layer at each end along the flow, in cells
    smagorinsky: 0.16,
    plateStart: 8, // first cell of the plate along z
    plateN: 6, // thickness of the N, in cells
    plateLattice: 2, // thickness of the lattice, in cells
    sliceGap: 2, // cells between the plate and the nearest plane that is shown
    pulse: 0.15, // a pulse of the whole column of fluid raises the pressure in proportion
    sweep: 8, // more fuses the lattice
    pointerDepth: 8,
    dragGain: 0.0004,
    dragLimit: 0.0008,
    deficitGain: 1, // 1 over the speed deficit, as a fraction of the free stream, that saturates
    vortexScale: 40, // 1 over the vorticity that saturates
    logoDim: 0.45, // factor of the logo's own colour under the flow
    startSteps: 4, // steps per frame at the start, always even
    minSteps: 2,
    maxSteps: 12,
    settleSteps: 1500, // steps before the still frame of a reduced-motion page
  },
  defaultPreset: "logo",
  presets: {
    logo: { tau: 0.505, inflow: 0.06, withLattice: true },
    n: { tau: 0.51, inflow: 0.07, withLattice: false },
  },
  grid(cfg, aspect) {
    const ny = cfg.gridHeight;
    const nx = Math.min(Math.round(ny * aspect), cfg.maxWidth);
    return { nx, ny, nz: cfg.depth, view: { x0: 0, x1: nx } };
  },
  solid(masks, grid, cfg) {
    const { nx, ny, nz } = grid;
    const solid = new Uint32Array(nx * ny * nz);
    for (let z = 0; z < nz; z++) {
      const inN = z >= cfg.plateStart && z < cfg.plateStart + cfg.plateN;
      const inLattice = cfg.withLattice && z >= cfg.plateStart && z < cfg.plateStart + cfg.plateLattice;
      if (!inN && !inLattice) continue;
      for (let i = 0; i < nx * ny; i++) {
        if ((inN && masks.n[i]) || (inLattice && masks.lattice[i])) solid[z * nx * ny + i] = 1;
      }
    }
    return solid;
  },
  sliceFirst(cfg) {
    return cfg.plateStart + Math.max(cfg.plateN, cfg.withLattice ? cfg.plateLattice : 0) + cfg.sliceGap;
  },
};

// The flow past the N in the plane of the drawing, with dye that the inflow carries in
// bands. The lattice has one plane, the flow runs along x, and the sponge lies outside the
// visible window.
const wake = {
  lattice: "d2q9",
  view: "dye",
  flowAxis: 0,
  defaults: {
    gridHeight: 256,
    maxWidth: 1024,
    logoX: 0.3, // the logo stands upstream, with room for the wake
    sponge: 32,
    tau: 0.52, // nu = (tau - 1/2) / 3
    inflow: 0.07, // lattice speed of the inflow, Mach 0.12
    smagorinsky: 0.16,
    nGrow: 2, // thick strokes shed vortices
    withLattice: false,
    stripes: 10, // dye bands along y
    dyeDecay: 0.9998, // factor of the dye in one step, so that it fades downstream
    pointerRadius: 12,
    startSteps: 10,
    minSteps: 4,
    maxSteps: 40,
    settleSteps: 4000,
  },
  defaultPreset: null,
  presets: {},
  grid(cfg, aspect) {
    const ny = cfg.gridHeight;
    const visible = Math.round(ny * aspect);
    const nx = Math.min(visible + 2 * cfg.sponge, cfg.maxWidth);
    return { nx, ny, nz: 1, view: { x0: (nx - visible) / 2, x1: (nx + visible) / 2 } };
  },
  solid: (masks) => Uint32Array.from(masks.n),
  sliceFirst: () => 0,
};

export const SCENES = { plate, wake };

// The knobs of a scene: the layers named above, with the options of the page last.
export function resolveScene(options) {
  const name = options.scene ?? "plate";
  const scene = SCENES[name];
  if (!scene) throw new Error(`Unknown scene: ${name}`);
  const given = Object.fromEntries(Object.entries(options).filter(([, value]) => value !== undefined));
  const preset = scene.presets[given.preset ?? scene.defaultPreset] ?? {};
  return { name, scene, cfg: { ...BASE, ...scene.defaults, ...preset, ...given } };
}
