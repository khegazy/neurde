// Copyright (c) 2025-2026 The Neurde authors
// SPDX-License-Identifier: Apache-2.0
// The dye view: the flow in the plane of the drawing, with dye and a vorticity tint.
//
// A semi-Lagrangian pass moves a passive scalar with the flow after every step (``dye.slang``),
// and the fragment shader (``render_dye.slang``) lays the vorticity tint and the dye over the
// logo, with solid cells in the teal of the glyph. It needs a lattice of one plane and the flow
// along x.

// The colours of the flow over the logo, as straight rgba in 0..1.
const PALETTE = {
  dye: [0.5, 0.62, 0.74, 0.5], // cool grey, near the lattice of the logo
  positive: [0.95, 0.5, 0.3, 0.55],
  negative: [0.35, 0.5, 1.0, 0.55],
  solid: [0.22, 0.698, 0.675, 1], // #38b2ac, the teal of the logo
};

const STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;

export async function createDyeView({ device, scene, cfg, grid, view, format, params, state, solid, logoTexture, logoSampler, shader }) {
  if (grid.nz !== 1 || scene.flowAxis !== 0) throw new Error("The dye view needs a lattice of one plane with the flow along x");
  const { nx, ny } = grid;
  const n = nx * ny;
  const [dyeModule, renderModule] = await Promise.all([shader("dye.wgsl"), shader("render_dye.wgsl")]);
  const dye = [0, 1].map(() => device.createBuffer({ size: n * 4, usage: STORAGE }));
  const dyeParams = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(dyeParams, 0, new Float32Array([ny / cfg.stripes, cfg.dyeDecay, 0, 0]));
  const style = device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const styleBytes = new Float32Array(20);
  styleBytes.set([...PALETTE.dye, ...PALETTE.positive, ...PALETTE.negative, ...PALETTE.solid]);
  styleBytes.set([30, 1.0, view.x0, view.x1], 16); // 1/30 is the vorticity that saturates
  device.queue.writeBuffer(style, 0, styleBytes);

  const C = GPUShaderStage.COMPUTE;
  const F = GPUShaderStage.FRAGMENT;
  const dyeKinds = ["uniform", "read-only-storage", "read-only-storage", "read-only-storage", "storage", "uniform"];
  const dyeLayout = device.createBindGroupLayout({
    entries: dyeKinds.map((type, binding) => ({ binding, visibility: C, buffer: { type } })),
  });
  const drawLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: F, buffer: { type: "uniform" } },
      { binding: 1, visibility: F, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: F, buffer: { type: "read-only-storage" } },
      { binding: 3, visibility: F, buffer: { type: "read-only-storage" } },
      { binding: 4, visibility: F, buffer: { type: "uniform" } },
      { binding: 5, visibility: F, texture: { sampleType: "float" } },
      { binding: 6, visibility: F, sampler: { type: "filtering" } },
    ],
  });
  const advectPipeline = device.createComputePipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [dyeLayout] }),
    compute: { module: dyeModule, entryPoint: "advect" },
  });
  const drawPipeline = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [drawLayout] }),
    vertex: { module: renderModule, entryPoint: "vertex_main" },
    fragment: { module: renderModule, entryPoint: "fragment_main", targets: [{ format }] },
    primitive: { topology: "triangle-list" },
  });
  // Group k reads dye buffer k and writes the other one, as the steps do with the populations.
  const advectGroups = [0, 1].map((k) =>
    device.createBindGroup({
      layout: dyeLayout,
      entries: [params, state, solid, dye[k], dye[1 - k], dyeParams].map((buffer, binding) => ({ binding, resource: { buffer } })),
    }),
  );
  const drawGroup = device.createBindGroup({
    layout: drawLayout,
    entries: [
      ...[params, state, dye[0], solid, style].map((buffer, binding) => ({ binding, resource: { buffer } })),
      { binding: 5, resource: logoTexture.createView() },
      { binding: 6, resource: logoSampler },
    ],
  });

  return {
    // The dye moves one step after each step of the flow.
    perStep(pass, k) {
      pass.setPipeline(advectPipeline);
      pass.setBindGroup(0, advectGroups[k % 2]);
      pass.dispatchWorkgroups(Math.ceil(nx / 16), Math.ceil(ny / 16), 1);
    },
    perFrame() {},
    update() {},
    draw(pass) {
      pass.setPipeline(drawPipeline);
      pass.setBindGroup(0, drawGroup);
      pass.draw(3);
    },
  };
}
