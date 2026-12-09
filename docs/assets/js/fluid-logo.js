// Copyright (c) 2025-2026 The Neurde authors
// SPDX-License-Identifier: Apache-2.0
// The front-page hero: the project logo in a lattice Boltzmann flow, computed live on WebGPU.
//
// A page that carries a ``#hero-container`` starts the demo when it loads this module. The
// container picks the scene with ``data-scene`` (see ``fluid/scenes.js``). Where WebGPU is
// missing or the device is lost, the canvas is removed and the container keeps the logo.

import { startFluidLogo } from "./fluid/runtime.js";

export { startFluidLogo };

async function autostart() {
  const container = document.getElementById("hero-container");
  if (!container) return;
  try {
    window.fluidLogo = await startFluidLogo(container, {
      scene: container.dataset.scene,
      logo: container.dataset.logo, // a logo other than assets/logo.svg
      ...window.fluidLogoOptions, // overrides of the knobs, for tuning
    });
  } catch (error) {
    console.warn("The fluid logo is off:", error.message);
    container.querySelector("canvas")?.remove();
    container.classList.add("no-webgpu");
  }
}

autostart();
