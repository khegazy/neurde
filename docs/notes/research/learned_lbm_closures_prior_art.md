---
kind: research
area: models
status: reference
opened: 2026-10-14
---

# Learned LBM closures: what the prior art does, and which citations were not read

**Status:** reference note for Stages 3-5 of [the subgrid dissipation plan](../plans/subgrid_dissipation_plan.md).
Nothing here is built. The classical baselines are in
[turbulence](../../lattice-boltzmann/eddy-viscosity.qmd) and [collisions](../../lattice-boltzmann/collisions.qmd).

## Read in full (the parts that fix a design)

- **Ortali, Gabbana, Demo, Rozza and Toschi, Phys. Rev. Research 7, 013202 (2025).** A network
  replaces the collision, local in space and time, pre- to post-collision populations. Training
  pairs are coarse-grained DNS: filter the pre-collision state at `t`, advance the DNS `cg` steps,
  filter that, and ANTI-STREAM it to get the coarse post-collision state. It was stable only with
  hard mass and momentum constraints and UNROLLED training over consecutive steps. Result (HIT,
  Re ~ 6000, 128^3 DNS, `cg` = 2 and 4): less dissipative than Smagorinsky, with an effective
  Smagorinsky constant about half of the baseline's and a NEGATIVE tail (backscatter). Neurde's
  ghost-subspace corrections conserve mass and momentum by construction, and its coarse-graining
  app (`neurde.apps.coarse_grain`) already filters populations; the anti-streaming step is not built.
- **The 2026 tau-orthogonal LBM paper (arXiv 2609.32892).** The SGS model is a macroscopic-velocity
  forcing fitted so a few integrated energy/enstrophy quantities per scale track DNS. Training data
  come from a predictor-corrector nudging of the coarse run (no differentiable solver needed).
  Calibrated Smagorinsky and WALE over-dissipate and BGK is unstable on the coarse grid; grid-scale
  oscillations remain and velocity fluctuations are only partly captured.
- **Guan et al., J. Comput. Phys. 458, 111090 (2022).** 2-D decaying turbulence: a-posteriori
  instability traced to poor backscatter prediction on a small training set; removing backscatter
  makes the model too diffusive; transfer learning to 16x higher Re.

## Reusable diagnostics

The fitted `C^2` field of a learned model and its negative fraction (Ortali); the KS distance
between long-run distributions of energy/enstrophy-type quantities as the a-posteriori metric (the
2026 paper); nudging as a data source when the coarse solver is too unstable to differentiate.

## Cited from memory, not read

Hou et al. 1996 (LBM Smagorinsky); Karlin, Bosch and Chikatamarla, PRE 90, 031302 (2014) (KBC);
Frapolli, Chikatamarla and Karlin, PRL 117, 010604 (2016) (a frame that follows the flow); arXiv 2508.06911
(Lagrangian entropic LBM, interpolation-free adaptive stencils); List et al. 2022
(differentiable-solver training); Corbetta et al., EPJE 46, 10 (2023). Read before building on any
of them.
