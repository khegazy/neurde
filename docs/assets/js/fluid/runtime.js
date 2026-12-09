// Copyright (c) 2025-2026 The Neurde authors
// SPDX-License-Identifier: Apache-2.0
// The runtime of the hero demo: a lattice Boltzmann flow around the project logo, on WebGPU.
//
// The shaders are written in Slang (docs/assets/shaders/*.slang) and compiled to WGSL by
// ``make shaders``. This file owns the device, the buffers, the frame loop and the pointer. What
// is simulated comes from a scene (``scenes.js``), and how it is drawn from a view
// (``view-slice.js``, ``view-dye.js``).

import { LATTICES, resolveScene } from "./scenes.js";
import { loadLogo, logoMasks, paintLogo } from "./logo.js";
import { createSliceView } from "./view-slice.js";
import { createDyeView } from "./view-dye.js";

const VIEWS = { slice: createSliceView, dye: createDyeView };
const STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
const PARAM_BYTES = 80; // the 20 four-byte words of ``Params`` in common.slang
const MODE_CHANNEL = 1;

async function fetchShader(device, name) {
  const url = new URL(`../../shaders/${name}`, import.meta.url);
  const response = await fetch(url, { cache: "no-cache" }); // revalidate: a rebuilt shader replaces the cached one
  if (!response.ok) throw new Error(`${name}: ${response.status}`);
  return device.createShaderModule({ code: await response.text() });
}

function bindLayout(device, kinds, visibility) {
  const type = { u: "uniform", r: "read-only-storage", w: "storage" };
  return device.createBindGroupLayout({
    entries: [...kinds].map((kind, binding) => ({ binding, visibility, buffer: { type: type[kind] } })),
  });
}

function bindGroup(device, layout, buffers) {
  return device.createBindGroup({
    layout,
    entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
  });
}

export async function startFluidLogo(container, options = {}) {
  const { name, scene, cfg } = resolveScene(options);
  const canvas = container.querySelector("canvas") ?? container.appendChild(document.createElement("canvas"));
  if (!navigator.gpu) throw new Error("WebGPU is not available");
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error("No WebGPU adapter");
  const device = await adapter.requestDevice({
    requiredLimits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
    },
  });

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cssWidth = container.clientWidth || 960;
  const cssHeight = container.clientHeight || 480;
  canvas.width = Math.round(cssWidth * dpr);

  const grid = scene.grid(cfg, cssWidth / cssHeight);
  const { nx, ny, nz, view } = grid;
  canvas.height = Math.round((ny * canvas.width) / (view.x1 - view.x0)); // square cells, so the logo is not stretched
  const n = nx * ny * nz;
  const lattice = LATTICES[scene.lattice];
  const populationBytes = lattice.q * n * 4;
  if (populationBytes > device.limits.maxStorageBufferBindingSize) throw new Error("The device cannot bind the lattice");

  const context = canvas.getContext("webgpu");
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: "opaque" });

  const shader = (file) => fetchShader(device, file);
  const lbm = await shader(`lbm_${scene.lattice}.wgsl`);

  const paramBytes = new ArrayBuffer(PARAM_BYTES);
  const paramU = new Uint32Array(paramBytes);
  const paramF = new Float32Array(paramBytes);
  const params = device.createBuffer({ size: PARAM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const populations = [0, 1].map(() => device.createBuffer({ size: populationBytes, usage: STORAGE }));
  const state = device.createBuffer({ size: n * 16, usage: STORAGE });
  const solid = device.createBuffer({ size: n * 4, usage: STORAGE });

  // The solid cells, and the whole logo at the pixel density of the canvas under the flow.
  const image = await loadLogo(options.logo ?? new URL("../../logo.svg", import.meta.url).href);
  device.queue.writeBuffer(solid, 0, scene.solid(logoMasks(image, grid, view, cfg), grid, cfg));
  const pixelsPerCell = canvas.width / (view.x1 - view.x0);
  const backdrop = paintLogo(image, canvas.width, canvas.height, pixelsPerCell, grid, view, view.x0, cfg).canvas;
  const logoTexture = device.createTexture({
    size: [canvas.width, canvas.height],
    format: "rgba8unorm",
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  device.queue.copyExternalImageToTexture({ source: backdrop }, { texture: logoTexture }, [canvas.width, canvas.height]);
  const logoSampler = device.createSampler({ magFilter: "linear", minFilter: "linear" });

  const lbmLayout = bindLayout(device, "urwrw", GPUShaderStage.COMPUTE);
  const lbmPipeline = (entryPoint) =>
    device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [lbmLayout] }),
      compute: { module: lbm, entryPoint },
    });
  const initPipeline = lbmPipeline("init_state");
  const stepPipeline = lbmPipeline("lbm_step");
  // Bind group k reads population buffer k and writes the other one.
  const stepGroups = [0, 1].map((k) => bindGroup(device, lbmLayout, [params, populations[k], populations[1 - k], solid, state]));
  const flowView = await VIEWS[scene.view]({ device, scene, cfg, grid, view, format, params, state, solid, logoTexture, logoSampler, shader });
  const groups = lattice.workgroup.map((size, axis) => Math.ceil([nx, ny, nz][axis] / size));

  const pointer = { x: 0, y: 0, force: [0, 0, 0], last: 0, px: null, py: null };
  const sliceFirst = scene.sliceFirst(cfg);
  let steps = 0;

  // The inflow rises from rest and may pulse. The plane that is shown may drift away from the
  // plate and back, on a triangle wave that is smoothed with a cosine.
  function frameInputs() {
    const ramp = Math.min(1, steps / cfg.rampSteps);
    const pulse = 1 + cfg.pulse * Math.sin((2 * Math.PI * steps) / cfg.pulsePeriod);
    const inflow = cfg.inflow * ramp * ramp * (3 - 2 * ramp) * pulse;
    let sliceZ = sliceFirst;
    if (cfg.sweep) {
      const phase = (steps % cfg.sweepPeriod) / cfg.sweepPeriod;
      const tri = phase < 0.5 ? 2 * phase : 2 - 2 * phase;
      sliceZ = Math.min(nz - 1, sliceFirst + Math.round((0.5 - 0.5 * Math.cos(Math.PI * tri)) * cfg.sweep));
    }
    // The floor keeps the free stream that the view divides by above zero.
    return { inflow, sliceZ, floor: Math.max(inflow, 0.01 * cfg.inflow) };
  }

  function writeParams({ inflow, sliceZ }) {
    const active = cfg.stir && performance.now() - pointer.last < 120;
    paramU.set([nx, ny, nz, MODE_CHANNEL, scene.flowAxis, sliceZ]);
    paramF.set([1 / cfg.tau, 1 / (0.5 + cfg.magic / (cfg.tau - 0.5)), inflow, cfg.sponge, cfg.magic, cfg.smagorinsky], 6);
    paramF.set([pointer.x, pointer.y, ...(active ? pointer.force : [0, 0, 0]), active ? cfg.pointerRadius : 0, cfg.pointerDepth, cfg.outletAnchor], 12);
    device.queue.writeBuffer(params, 0, paramBytes);
  }

  // Start from the inflow velocity: init writes population buffer 0, which the first step reads.
  writeParams(frameInputs());
  {
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(initPipeline);
    pass.setBindGroup(0, stepGroups[1]);
    pass.dispatchWorkgroups(...groups);
    pass.end();
    device.queue.submit([encoder.finish()]);
  }

  // The count is even: the two population buffers swap every step.
  function advance(count) {
    if (count % 2) throw new Error("A frame takes an even number of steps");
    const inputs = frameInputs();
    writeParams(inputs);
    flowView.update({ inflow: inputs.floor });
    const encoder = device.createCommandEncoder();
    let pass = encoder.beginComputePass();
    for (let k = 0; k < count; k++) {
      pass.setPipeline(stepPipeline);
      pass.setBindGroup(0, stepGroups[k % 2]);
      pass.dispatchWorkgroups(...groups);
      flowView.perStep(pass, k);
    }
    flowView.perFrame(pass);
    pass.end();
    pass = encoder.beginRenderPass({
      colorAttachments: [{ view: context.getCurrentTexture().createView(), loadOp: "clear", storeOp: "store" }],
    });
    flowView.draw(pass);
    pass.end();
    device.queue.submit([encoder.finish()]);
    steps += count;
  }

  // The pointer pushes the fluid in the plane, and drags it along the flow, which leaves a
  // trail of slow fluid behind the pointer.
  canvas.addEventListener("pointermove", (event) => {
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    if (pointer.px !== null) {
      const clamp = (v) => Math.max(-cfg.pointerLimit, Math.min(cfg.pointerLimit, v));
      const force = [clamp((x - pointer.px) * cfg.pointerGain), clamp((y - pointer.py) * cfg.pointerGain), 0];
      force[scene.flowAxis] -= Math.min(cfg.dragLimit, Math.hypot(x - pointer.px, y - pointer.py) * cfg.dragGain);
      pointer.force = force;
    }
    pointer.px = x;
    pointer.py = y;
    pointer.x = view.x0 + (x / rect.width) * (view.x1 - view.x0);
    pointer.y = (y / rect.height) * ny;
    pointer.last = performance.now();
  });

  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let running = !reduced;
  let visible = true;
  new IntersectionObserver((entries) => {
    visible = entries[0].isIntersecting;
  }).observe(canvas);
  if (reduced) {
    for (let done = 0; done < cfg.settleSteps; done += 250) advance(250);
    advance(2);
  }

  // A lost device (a driver reset, a switch of GPU) ends the demo, and the logo stays.
  device.lost.then((info) => {
    if (info.reason === "destroyed") return;
    running = false;
    canvas.remove();
    container.classList.add("no-webgpu");
  });

  // The step count follows the frame time: a slow GPU takes fewer steps per frame and the
  // flow runs slower, a fast one takes more. Both stay even.
  let perFrame = cfg.startSteps;
  let last = performance.now();
  let slow = 0;
  let fast = 0;
  function loop(now) {
    const delta = now - last;
    last = now;
    if (running && visible && !document.hidden) {
      advance(perFrame);
      slow = delta > 22 ? slow + 1 : 0;
      fast = delta < 18 ? fast + 1 : 0;
      if (slow >= 3) (perFrame = Math.max(cfg.minSteps, perFrame - 2)), (slow = 0);
      if (fast >= 90) (perFrame = Math.min(cfg.maxSteps, perFrame + 2)), (fast = 0);
    }
    requestAnimationFrame(loop);
  }
  requestAnimationFrame(loop);

  return {
    device,
    scene: name,
    grid,
    get steps() {
      return steps;
    },
    get stepsPerFrame() {
      return perFrame;
    },
    advance,
    pause: () => (running = false),
    resume: () => (running = !reduced),
    // Run `count` steps and read the canvas in the same task, for a test.
    snapshot(count = 0) {
      if (count) advance(count);
      return canvas.toDataURL("image/png");
    },
  };
}
