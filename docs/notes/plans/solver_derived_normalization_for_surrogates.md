---
kind: plan
area: models
status: proposed
opened: 2026-11-03
---

# Normalization and featurization derived from the solver, not from the data

**Status:** OPEN, design note. Raised 2026-11-03 by the repository owner. No code and no
group: this file fixes what the proposal is, what it must be checked against, and what is
unknown. Nothing here changes a run.

**Goal.** A common normalization for learned surrogates of a kinetic (lattice) solver whose
every constant is a product of the **discretization, the physics and the case configuration**,
and of no statistic of a dataset. Surrogates in the literature mostly neglect the physical
meaning of units (§6); a normalization that is a derived object of the solver would address that,
and would be shared by every physics through one contract.

## 1. Where we are

| Place                                                                                                                                                                                              | What it does                                                                                                                                                                                                                                                                                                                                   | Data-dependent?                                                                                                                                                                    |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `normalization: none \| batch` ([`docs/utils/normalization.qmd`](../../utils/normalization.qmd))                                                                                                   | per-variable mean/std with running statistics                                                                                                                                                                                                                                                                                                  | `batch`: yes. It also breaks the moment identities when applied to populations ([`batch_normalization_full_rollout.md`](../issues/batch_normalization_full_rollout.md)).           |
| `representation: raw \| center \| zscore \| physics` on `block_cnn` ([`docs/learned-closures/representation.qmd`](../../learned-closures/representation.qmd), poster `neurde-windowed-surrogates`) | `physics`: $g_i = (f_i - w_i\rho_0)/(\sqrt{w_i}\,u_\text{ref})$, $u_\text{ref} = \mathrm{Ma}\,c_s$                                                                                                                                                                                                                                             | no. On one case (2D HIT, Ma 0.1, 128², one-step error of $F$, 2 epochs, 3 seeds) it matches `zscore` (4.34e-8 vs 4.44e-8) and is 3x better than `raw`/`center` (1.43e-7, 1.54e-7). |
| the MHD surrogate ladder, scratch code `msl/` (2026-10-31)                                                                                                                                         | macro: $\rho/\rho_0,\ \mathbf u/c_0,\ \mathbf B/b_0,\ p/p_0$ from frame 0 (centred $\rho$, $p$), increment scale = train rms of the one-frame change. Meso whole step: $\tilde f = f/(w_q s_g)$, **not centred, not scaled by the Mach number, no input standardization**. Meso collision nets: Hermite modes standardized by train constants. | partly (the increment scale and the collision-net standardization)                                                                                                                 |

What this leaves open, as a hypothesis and not a finding: the whole-step meso net reads $\tilde f$
with fluctuations of about 0.1 of the background and $f^\text{neq}$ at about $10^{-3}$, with an
amplitude that varies by $M_s$ (0.15 to 1) across regimes. Stage 3b found the population input
state alone worth about 0 (tier 128) and 0.015 (tier 64); an input that hides $f^\text{neq}$
could be part of why. Untested.

## 2. What may enter a normalization

1. **Constants of the lattice and the physics.** $w_i$, $c_i$, $c_s$; each population group's
   moment definition (the physics declares it: `neurde.fields.variables`, `Population`); the units system
   (`neurde.units`: dx = dt = 1, density gauge, temperature scale derived from the equation of state).
2. **The case configuration**, i.e. the _flow-defining_ scales of
   [`flow_scales_vs_normalization_scales.md`](flow_scales_vs_normalization_scales.md) (`U0`, `rho0`,
   Ma, $M_A$, the relaxation excess, the steps per frame). They are authored before any run, so
   they are not data statistics, but they are physics: that issue says they must be recorded with a
   dataset. This proposal depends on it.
3. **Never** a statistic of a training set, a batch or a trajectory (running means, z-scores,
   per-instance RMS).

## 3. The construction (proposal)

Four ingredients, each derived, for a population group $g$ with nodes $i$:

1. **Reference state = the physics' own equilibrium at the problem's reference state:**
   $f^\text{ref}_{g,i} = f^\text{eq}_{g,i}\big(Q_\text{ref}\big)$. For the athermal physics this is $w_i\rho_0$
   (the rest state of the poster). For the compressible MHD physics, whose equilibrium is linear in the
   state and its flux, $f^\text{eq}_i = w_i\,(Q + c_i\!\cdot\!\Phi(Q)/c_s^2)$, it includes the flux part
   (the momentum group at rest carries $p_0 + |\mathbf B_0|^2/2$): no group-specific rest state to write
   by hand.
2. **Metric.** $\sqrt{w_i}$ per node, so that the conserved moments are orthogonal directions of the
   input (the $\sum_i \delta f_i^2/(2w_i)$ quadratic form). **Open for MHD** (§7.1).
3. **Amplitude scale** per group from the flow reference: $\sigma_g = u_\text{ref}\times\text{unit}_g$,
   with $u_\text{ref} = M_s c_0$ in lattice units (the manifest's definition of `sonic_mach`) and
   $\text{unit}_g$ the group's moment unit ($\rho_0$, $\rho_0 c_0$, $p_0$, $b_0$). Makes the
   fluctuation O(1) for every regime.
4. **Increment scale (a unit of time).** The target of a frame step is scaled by the _steps per
   frame_ times a per-step scale, both from the discretization: $s_c = n_\text{save}\,c_0/k$ cells
   per frame (`msl.conditioning`). Replaces "train rms of the one-frame change".

$$
g_{g,i} \;=\; \frac{f_{g,i} - f^\text{eq}_{g,i}(Q_\text{ref})}{\sqrt{w_i}\;\sigma_g}, \qquad
   \Delta g \;=\; \frac{\Delta f}{\sqrt{w_i}\,\sigma_g\,s_c\,\kappa} \quad(\kappa\ \text{a per-step scale, open}).
$$

The map is affine per channel, exactly invertible, and applied in the carrier's precision (fp64)
before any cast, as `representation.qmd` does.

## 4. Features: the physics embedding

The conditioning vector of the ladder maps the nine regime numbers over the generator's sampling
ranges, which are **dataset constants**, not solver ones. The solver-derived version uses
dimensionless numbers computed from the configuration, each with a fixed natural reference:

- $M_s$, $M_A$, $\beta$ (already dimensionless);
- the cell Reynolds numbers from the relaxation excess in lattice units (viscosity and resistivity in
  cells$^2$ per step);
- the step in cells, $s_c$ and $s_u$ (the study's main finding: they carry the gain of the
  conditioning, and a swap of $M_s$ destroys it);
- $k_p\,\Delta x$ (the energy-containing scale in cells);
- the elapsed turnovers only as a clock, if at all (it added nothing once the step size was given).

The map to a bounded range is a fixed function such as $\ln v$ about the natural reference, or
Wang, Wu and Xiao's $q/(|q|+|q^*|)$ (2017), not the generator's min and max.

## 5. Contract tests (the proposal is a function of solver + case, and nothing else)

1. **Gauge invariance.** $\rho \to c\rho$ (the free density gauge) leaves the normalized input unchanged.
2. **Orthogonality** of the conserved moments in the metric (the existing pin for the athermal
   case: `test_the_physics_scaling_makes_the_conserved_moments_orthogonal`).
3. **Dimensionless equivalence.** Two cases with equal dimensionless numbers and different lattice
   units normalize to the same state (extends `tests/normalization/test_unit_invariance.py`).
4. **Invertibility** to roundoff in fp64.
5. **No data in the signature.** The function takes the physics, the units and the case configuration, and
   nothing else (a test, in the repo's style).
6. **Tier transfer** (a check, not a unit test): the same normalized input for the box mean of a state at
   two resolutions up to the filter.

## 6. Prior work (searched 2026-11-03; nine web searches and one page read, not a systematic review)

Dimensional analysis in learned models (none of these is for kinetic or lattice populations):

- **Villar, Yao, Hogg, Blum-Smith, Dumitrascu**, _Dimensionless machine learning: imposing exact units
  equivariance_, JMLR 24 (2023), 22-0680: exact units equivariance by building dimensionless inputs
  (Buckingham Pi) and rescaling outputs; gains in and out of distribution on small problems.
- **Bakarji, Callaham, Brunton, Kutz**, _Dimensionally consistent learning with Buckingham Pi_,
  Nat. Comput. Sci. (2022), arXiv 2202.04643: discovers the dimensionless groups from data.
- _Multi-scale physics-informed machine learning using the Buckingham Pi theorem_, J. Comput. Phys.
  474 (2023) 111810 (authors not checked): dimensionless data generalizes better than dimensional
  data when dynamic similitude holds between systems.
- **DimINO** (arXiv 2410.05894): `DimNorm` and redimensionalization for neural operators, a
  "Similar Transformation Invariance" test (a rescaling of units must leave the prediction unchanged
  up to the inverse scaling), up to 76 % gain on Advection, Burgers, diffusion-reaction and
  Navier-Stokes; appending the dimensionless numbers as inputs did not help.
- **GLOBE** (Sharpe, arXiv 2511.15856): all inputs dimensionless, reference lengths as $\ln(\ell_i/\ell_j)$
  features; argues explicitly against z-scoring for physics (the scale varies with condition, hides
  physical meaning, can inflate the apparent performance); steady boundary-element PDEs.
- A **π-invariant test-time projection** for out-of-range inputs (OpenReview `2FFhwssQda`; venue and
  status not checked).
- _(unchecked)_ GLOBE cites "Sharpe & Hansman 2025" for nondimensionalization throughout the data
  pipeline; probably NeuralFoil (arXiv 2503.16323).

Data-dependent normalization in PDE foundation models (the practice this proposal replaces):

- **MPP** (McCabe et al., arXiv 2310.02994) and **MORPH** (arXiv 2509.21670): reversible instance
  normalization, per-sample mean and std. **Walrus** (arXiv 2511.15684): inputs by RMS over space-time
  of the history, the predicted increment de-normalized by the RMS of the increment, per trajectory in
  pretraining and with dataset statistics when fine-tuning; the paper notes that the scale matters for
  non-linear dynamics.

For lattice and kinetic surrogates:

- **Corbetta, Gabbana, Gyrya, Livescu, Prins, Toschi**, _Toward learning Lattice Boltzmann collision
  operators_, EPJ E 46 (2023): density-normalized populations, a softmax last layer (positivity), a
  relative loss ("population magnitudes scale with $w_i$"). The closest to a lattice-derived
  normalization found; it is a density gauge normalization, not a reference-state, metric or
  amplitude scaling.
- **Bedrunka et al. 2025** (arXiv 2412.08229): a network on Hermite moments of an equivariant MRT
  collision. Whether and how its inputs are normalized was not checked.
- **learned closure**, _Neural equilibria for long-term prediction of nonlinear conservation laws_ (arXiv
  2501.06933) and _Kinetic data-driven approach to turbulence subgrid modeling_ (arXiv 2403.18466):
  normalization not checked.
- **Wang, Wu, Xiao** (Phys. Rev. Fluids 2, 034603, 2017): non-dimensional, Galilean-invariant
  features normalized by $q/(|q|+|q^*|)$ for a RANS closure; the features are what extrapolated.

**What I did not find** in these searches: a derivation of the normalization of _populations_ (a
reference state from the physics' equilibrium, a metric from the lattice, an amplitude from the case
Mach number) for learned LBM surrogates; a treatment of the _time step in cells_ as a unit of the
increment target; or a contract-test style check that a surrogate's input is a function of the
solver and the case alone. The absence is from a limited search: it needs a proper pass (Google
Scholar on "lattice Boltzmann" with "neural" and "nondimensional", the Corbetta and Bedrunka
follow-ups, the kinetic-theory ML literature) before anything is said to be new.

## 7. Open questions

1. **The metric for a relaxation system.** The $\sqrt w$ weighting is the linearized entropy
   $\sum \delta f^2/(2w)$ of the athermal BGK. The compressible MHD physics is a relaxation system, with one
   linear-equilibrium population set per conserved variable and no H function of its own
   ([`h_function_units.md`](../issues/h_function_units.md) is about the athermal one). Candidates: $w^{-1}$
   per group, with each group scaled by its own moment unit; or the Hessian of the ideal-MHD mathematical
   entropy (the symmetrizer) in the conserved variables, which would make the groups commensurate
   by theory instead of by units. Not settled.
2. **Reference state with a zero mean** (no uniform field, no mean flow): the group's scale is then
   the fluctuation amplitude, from the case configuration (`density_rms`, $M_A$), not from the data.
3. **Decaying flows.** A fixed scale from the initial state shrinks the signal as the flow decays; the
   poster argues a fixed constant is the point. Check against a running scale.
4. **The per-step scale $\kappa$** of the increment target, and whether scaling by $s_c$ moves part of
   the gain of the step-size conditioning into the units (a testable prediction: the unconditioned arm
   closes part of its gap to `dt2`).
5. **Where it lives.** An option on the surrogate configs (as `representation:` is now), or a
   `normalization: physics` of `neurde.normalization`, derived from the physics' declarations. The second is
   the general one and fits the repo's rule that the class that writes a name declares it
   (`variables()`).
6. **Coarse tiers.** A filtered state carries no populations; seeding by equilibrium makes the
   reference state the natural one, but the non-equilibrium part is then absent from the input by
   construction.

## 8. Experiments, for later (not run)

On the 24 regimes of dataset B and the same recipe as stage 3b: the current scaling, the generalized
`physics` representation, and a train z-score, on `macro_dt2`, `meso_mac_dt2` and
`meso_popmacro_dt2` (isolates whether the input state was handicapped); the increment scale by $s_c$
against the train rms, with and without the step-size conditioning; and the contract tests of §5 first,
since they need no training.
