---
kind: plan
area: finite_volume
status: open
opened: 2026-11-11
---

# Adaptive mesh refinement of the finite-volume solver: what is built and what comes next

**Status:** open. The first step is built (a static refined patch of either face-flux transport
in either gauge, subcycled in time,
[`solver.qmd`](../../finite-volume/solver.qmd), "Adaptive mesh refinement"), and so is the
lattice Boltzmann slab with the volumetric exchange
([`amr.qmd`](../../lattice-boltzmann/amr.qmd)). Both run through the simulator from a case's
`refinement` block ([config](../../config/case-blocks.qmd#refinement)), and the patch is recorded
beside the run's file. This note holds the steps after them and the direction they serve.

## The direction

Learnable components are the point of Neurde's kinetic models, and refinement is one place for
one: a policy that decides, block by block, whether to keep, refine or coarsen. Yang et al.
(AAMAS 2023, _Multi-agent reinforcement learning for adaptive mesh refinement_) formulate it as a
cooperative Markov game over the elements, with a graph-attention value network, observations
of the log of the local error and the refinement depth, edge features from the neighbours and the
velocity, and a reward from the global error and the degrees of freedom. Its gain over a
threshold on the local error is _anticipation_: refining where a feature will arrive before it
does, so the mesh is updated rarely. Nothing in the first step forecloses that, and nothing in it
builds it.

What makes a learned policy possible here is that a policy is a component with a typed
contract, as a closure is: per-block features in, one of keep, refine or coarsen out. A
threshold rule and a learned policy implement the same one.

## Steps, in the order they pay

1. **A refinement criterion in place of a fixed box.** The dimensionless second-derivative
   indicator of Löhner (1987) (local, any variable, a few stencil operations; the default of
   PARAMESH and FLASH), flagging blocks of a fixed size, with the buffer cells and the 2:1
   level balance of the fixed-block codes. Berger and Colella's caution applies: a strong shock
   that crosses a coarse-fine interface sends O(1) spurious waves into the post-shock state, so a
   strong shock is refined along its whole path or not at all. Their Mach-10 case with a grid
   boundary forced across the shock is a negative test.
2. **Several patches per level, and levels beyond two.** `Patch` and the register are written
   for one box; the hierarchy is a list of levels each holding patches, owned by the solver, not
   the context (which is built once and holds the base level).
3. **Forcing, and the compressible MHD populations.** The
   compressible gas is built ([`amr.qmd`](../../finite-volume/amr.qmd)); a staged source shifts the conserved moments
   of the populations a step leaves, which the transfers do not correct for, and the MHD
   populations (momentum and field, with components) were not run.
4. **The learned policy.** First a supervised one: a network that predicts the error a
   coarse block will have a regrid interval ahead, from the current state, trained on rollouts
   and the coarse-grained fine data the repository already scores against; a regrid then marks
   the blocks it ranks highest. Reinforcement learning (the paper's value decomposition over
   blocks, centralised training and decentralised execution) only if that falls short; it needs
   a cheap reset of the environment (build once, repaint an initial state per episode) and the
   hierarchy's regrid inside an episode.
5. **A prolongation of the order of the step, learned or not.** The limited-linear
   interpolation of the ghost cells is second order, and with the fifth-order semi-Lagrangian
   read it is the interface's error: for a smooth flow the coarse level alone beats the
   composite ($5 \times 10^{-6}$ against $10^{-4}$ at 32 cells a wavelength; attributed to the prolongation because the interior is exact with exact ghost cells), and the patch pays
   only from about eight cells a wavelength down. A higher-order, still limited, prolongation
   (a parabola with a limiter, or the donor profile of the reconstruction the step uses) is the
   first thing to try. A learned one is the second:
   **A learned prolongation.** When a block is refined, the fine state is interpolated from the
   coarse one; a learned interpolant (the repository scores super-resolution already) could do
   it, and for the lattice Boltzmann method it is where the non-equilibrium part of a refined
   population would be reconstructed, which is the place for a learned closure.

## What the first step leaves out on purpose

- The lattice Boltzmann method needs time refinement (the lattice velocity ties a level's time
  step to its cell size) and a treatment of the non-equilibrium part at the interface.
  Filippova and Hanel (1998) rescale what leaves the coarse grid, Dupuis and Chopard (2003)
  what arrives, with interpolation in space and time, both tied to the relaxation time, so to
  the collision model; Rohde et al. (2006) move mass between the grids with no rescaling, so any
  collision model works. For a framework with entropic, regularized and learned closures the
  last is the safer start, and it is what `neurde/solver/lbm/amr/` does, for a slab only. What the
  LBM hierarchy leaves out is listed in
  [`amr.qmd`](../../lattice-boltzmann/amr.qmd) ("Not built"); the open ones that matter most are
  the box patch (a diagonal link crosses a corner, so the corner cells need their own
  treatment), the collisions that carry state, and Bouzidi walls and forcing at the patch. The
  slab's ghost cells are interpolated with the central slope, bounded to the range of the
  neighbours, because the limiter of the finite-volume solver's slope flattens the antinodes
  of a wave into an interface error; at Re 1000 the slab wants the `hrr` collision
  (`docs/notes/research/lbm_amr_interface_error.md`).
- Unstructured and moving meshes (a Voronoi mesh, [Springel 2010]) are a different
  discretisation: `Grid` and the tensor layout are structured. Transferring data between mesh
  representations is not conservative unless it is made so; Lewis et al. (2025) report a few
  percent in mass and energy for a Voronoi mesh interpolated onto an AMR grid, which is why the
  transfers here are conservative by construction.

## Not verified

The patch solver and the register are checked in two physics (weakly compressible isothermal, and
the compressible gas on D2Q16; both 2-D periodic boxes with a smooth flow, the gas also
with a density ratio of eight), on the face-flux transport (reconstruction `mp5`, radius 2) and,
for the gas, on the semi-Lagrangian one; the ghost width rule ($r + 1$) was also measured with the
gas with the default MUSCL (exact from three ghost cells, from one without). A shock
crossing the interface, a forced run, the MHD populations,
and the gas at a strong temperature ratio were not run. Three dimensions and a non-periodic domain boundary at the
patch were not run.
