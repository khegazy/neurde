---
kind: plan
area: models
status: proposed
opened: 2026-10-13
---

# Non-local models and equivariance: where they make sense

**Status:** ideas (2026-10-13). Nothing here is built or measured; the arguments are from the physics and from what the
data analysis so far showed. Context: `subgrid_dissipation_plan.md` (the task most of this serves),
`stability_training_loss_gradients.md` (the teacher EDA), `docs/utils/augmentation.qmd` (the geometric augmentation that is
built).

## The frame

Neurde models the LBM way: a **local collision** and a **global streaming**. Local collision is right wherever the physics
is local, which is the Boltzmann operator in the continuum limit: the stability `alpha`, the learned closure equilibria and the ELBM
root stay local models. Streaming for integer-link lattices is exact and cheap, so it is not a target. A non-local model
earns its place only where something has been thrown away, and that comes in four forms.

## 1. Subgrid closure (the current task)

Filtering makes the closure non-local: the subgrid stress depends on the unresolved neighbourhood. The local populations
carry the strain only to the order of their nonequilibrium part, so a local model sees the Chapman-Enskog strain and none of
the scale-similarity part, which comes from neighbouring cells.

- **A scalar `alpha` cannot represent it.** It is an isotropic, purely dissipative eddy viscosity: no anisotropy, no
  backscatter. A non-local model can output a symmetric stress `tau_ij`, which enters an LBM as a relaxation of the second
  moment (MRT / regularized) or as a stress-divergence source. This is the "`alpha` is the wrong target" direction.
- **The a-priori study can decide it before any rollout training.** Predict the filtered stress (or `nu_t`) from a
  hierarchy of inputs: the local departure moments; plus a 3 x 3 gradient stencil of the resolved fields; plus a small
  convolutional receptive field. The gain of each step is the evidence for how much context matters. Stage 2 of the plan.

## 2. A learned correction on a coarse or large-step solver

A convolutional residual applied after each step of a coarse solver, trained through short rollouts (solver in the loop: Um
et al., NeurIPS 2020; Kochkov et al., PNAS 2021). It is the best-documented use of a non-local model for under-resolved
flow, and it fits `train_solver`. Parameterize the correction in the null space of the conserved moments: a correction with
zero mass and momentum (and energy where the physics conserves it) moments keeps conservation exactly, and is then a
non-local collision.

## 3. Walls, obstacles and interfaces

Wall models, immersed-boundary cells and the heterogeneous-medium acoustic interface (`docs/kinetic-theory/physics.qmd`, "The gaps")
depend on geometry in a way a local collision cannot see. Secondary: the geometry breaks the symmetries, so such a model
would work in a frame aligned with the wall normal and be equivariant in-plane only.

## 4. Transport where streaming is not exact

Integer-link streaming stays. The exception is the semi-Lagrangian and DUGKS reads in the finite-volume solver, where interpolation error is
numerical diffusion: a learned limiter or reconstruction stencil (Bar-Sinai et al., PNAS 2019) is the one place transport is
worth a model. It would follow the symmetric K3-TVD limiter of the limited semi-Lagrangian read, which supplies the
conservative structure a learned stencil must keep.

Not worth a model: replacing integer-link streaming; the `alpha` / stability model (local by kinetic theory); the
equilibria.

## Equivariance

The strongest argument is the data: the teacher EDA found a few dozen independent samples per trajectory, and an 8-fold
symmetry (48 in 3-D) is worth most where data is scarce. A closure with a preferred direction also adds grid-aligned
dissipation that accumulates over a rollout.

| Level                                             | What it is                                                                 | Status                       |
| ------------------------------------------------- | -------------------------------------------------------------------------- | ---------------------------- |
| Invariant features (local scalars)                | the departure moments are rotation-invariant scalars                       | done                         |
| Augmentation                                      | a random group element per train sample (`neurde.data.augmentation`)        | built; approximate           |
| Frame averaging (Puny et al., ICLR 2022)          | average any network over the group: exact equivariance, 8x evaluation cost | idea; reuses `Isometry.move` |
| Group convolutions (Cohen and Welling, ICML 2016) | D4 / O_h weight tying in plain torch, no dependency                        | idea; more work              |

Frame averaging is the cheapest exact route: it needs only the laws `neurde.data.augmentation.group` already has (scalar,
vector, axial, population). A stress-tensor output needs one more, `tau' = M tau M^T`; `Kind.SYMMETRIC_MATRIX` of the
calculators already names the field.

### Caveats

- **Only the discrete group is exact.** A rotation by another angle is not a symmetry of the lattice, and the thermal D2Q9
  anisotropy is real for a closure that carries no extension of its pressure tensor (`CompressibleFluids.anomaly_compensation` cancels it for the analytic ones). A learned closure may need to break continuous isotropy to compensate it,
  while keeping D4 (O_h).
- **Galilean invariance** probably matters more for a closure than rotation, and cannot be augmented: LBM is not Galilean
  invariant at finite Mach. It has to come from the features (peculiar-velocity and gradient inputs, not absolute velocity).
  The departure-moment features already are.
- **Equivariance constrains the model, not the data.** It stays valid for a flow with a preferred direction, because the
  closure is a function of the state. Augmentation assumes symmetric dynamics, which the case gating checks (forcing, obstacles,
  walls, a shifted lattice).
- **Gated physics.** Augmentation is available for the isothermal and compressible fluids physics only; MHD (axial field),
  shallow water (bed) and acoustic (medium) have no tested law yet.

## Proposal

Run the equivariance question as an ablation inside the stage-2 a-priori study: no augmentation, augmentation, and exact
equivariance by frame averaging, each at receptive fields from local up to a few cells. It is cheap and decides whether group
convolutions are worth building. Stage 1 (baselines) comes first: a learned closure needs something to beat.

## References

- Um, Brand, Fei, Holl, Thuerey, "Solver-in-the-loop: learning from differentiable physics to interact with iterative PDE
  solvers", NeurIPS 2020.
- Kochkov et al., "Machine learning-accelerated computational fluid dynamics", PNAS 118(21), 2021.
- Bar-Sinai, Hoyer, Hickey, Brenner, "Learning data-driven discretizations for partial differential equations", PNAS
  116(31), 2019.
- Puny, Atzmon, Smith, Misra, Grover, Ben-Hamu, Lipman, "Frame averaging for invariant and equivariant network design",
  ICLR 2022.
- Cohen, Welling, "Group equivariant convolutional networks", ICML 2016.
- Weiler, Cesa, "General E(2)-equivariant steerable CNNs", NeurIPS 2019.
- Ling, Kurzawski, Templeton, "Reynolds averaged turbulence modelling using deep neural networks with embedded invariance",
  J. Fluid Mech. 807, 2016.
