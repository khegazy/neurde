// Copyright (c) 2025-2026 The Neurde authors
// SPDX-License-Identifier: Apache-2.0
// The slice view: one plane of the flow, drawn over the dimmed logo.
//
// A compute pass extracts the vorticity and the flow-wise speed of the plane (``slice.slang``).
// The fragment shader (``render_slice.slang``) tints the logo teal where the plane is slower
// than its free stream, purple where it is faster, and adds a red or blue haze by the vorticity
// normal to the plane. It works on a lattice of one plane as well.

// The colours of the plane over the logo, as straight rgba in 0..1.
const PALETTE = {
  deficit: [0.22, 0.7, 0.67, 0.85], // the teal of the logo
  excess: [0.62, 0.4, 0.95, 0.7], // purple
  positive: [0.95, 0.4, 0.3, 0.5],
  negative: [0.35, 0.5, 1.0, 0.5],
};

export async function createSliceView({ device, cfg, grid, view, format, params, state, logoTexture, logoSampler, shader }) {
  const { nx, ny } = grid;
  const [sliceModule, renderModule] = await Promise.all([shader("slice.wgsl"), shader("render_slice.wgsl")]);
  const slice = device.createBuffer({ size: nx * ny * 16, usage: GPUBufferUsage.STORAGE });
  const style = device.createBuffer({ size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const styleBytes = new Float32Array(24);
  styleBytes.set([...PALETTE.deficit, ...PALETTE.excess, ...PALETTE.positive, ...PALETTE.negative]);
  styleBytes.set([cfg.deficitGain, cfg.vortexScale, cfg.logoDim, 0, view.x0, view.x1], 16);

  const C = GPUShaderStage.COMPUTE;
  const F = GPUShaderStage.FRAGMENT;
  const sliceLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: C, buffer: { type: "uniform" } },
      { binding: 1, visibility: C, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: C, buffer: { type: "storage" } },
    ],
  });
  const drawLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: F, buffer: { type: "uniform" } },
      { binding: 1, visibility: F, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: F, buffer: { type: "uniform" } },
      { binding: 3, visibility: F, texture: { sampleType: "float" } },
      { binding: 4, visibility: F, sampler: { type: "filtering" } },
    ],
  });
  const slicePipeline = device.createComputePipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [sliceLayout] }),
    compute: { module: sliceModule, entryPoint: "extract_slice" },
  });
  const drawPipeline = device.createRenderPipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [drawLayout] }),
    vertex: { module: renderModule, entryPoint: "vertex_main" },
    fragment: { module: renderModule, entryPoint: "fragment_main", targets: [{ format }] },
    primitive: { topology: "triangle-list" },
  });
  const sliceGroup = device.createBindGroup({
    layout: sliceLayout,
    entries: [params, state, slice].map((buffer, binding) => ({ binding, resource: { buffer } })),
  });
  const drawGroup = device.createBindGroup({
    layout: drawLayout,
    entries: [
      { binding: 0, resource: { buffer: params } },
      { binding: 1, resource: { buffer: slice } },
      { binding: 2, resource: { buffer: style } },
      { binding: 3, resource: logoTexture.createView() },
      { binding: 4, resource: logoSampler },
    ],
  });

  return {
    // Nothing happens between the steps of a frame.
    perStep() {},
    // After the steps: extract the plane that the frame shows.
    perFrame(pass) {
      pass.setPipeline(slicePipeline);
      pass.setBindGroup(0, sliceGroup);
      pass.dispatchWorkgroups(Math.ceil(nx / 16), Math.ceil(ny / 16), 1);
    },
    // The free stream of the plane is floored by the inflow of this frame.
    update({ inflow }) {
      styleBytes[19] = inflow;
      device.queue.writeBuffer(style, 0, styleBytes);
    },
    draw(pass) {
      pass.setPipeline(drawPipeline);
      pass.setBindGroup(0, drawGroup);
      pass.draw(3);
    },
  };
}
