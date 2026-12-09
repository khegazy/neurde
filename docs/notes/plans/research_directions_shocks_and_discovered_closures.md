---
kind: plan
area: models
status: proposed
opened: 2026-10-14
---

# Research directions: shock capturing, hypersonics, and discovered closures

> **Status (October 2026): scoping only.** Nothing here is implemented. Claims are marked
> _verified_ (run or read in this repo/paper), _recollection_ (from memory, check before citing)
> or _hypothesis_ (an idea of ours, untested). Novelty has been checked with a handful of web
> searches, not a systematic review.

## Premise

Look for traditional weaknesses of numerical simulation where Neurde (LBM, DUGKS, the finite-volume solver, learned closure,
stability models, coarse-graining tiers) is positioned to push things forward, preferably with an
ML or symbolic-discovery component. The recurring thread is **learn something, distill it to a
closed form, then derive why it works**.

## 1. Candidate directions

| #   | Weakness                                                                                | Idea                                                                                                                                    | Question                                                                               | Neurde's edge                                                                                                                                                               |
| --- | --------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Shocks make LBM unstable; fixes (artificial viscosity, limiters) are bolted on          | Learned and symbolic stabilizers/limiters, compared with the entropy-limiter / Ducros / pressure-sensor stabilizers in the working tree | Does a learned local dissipation beat hand-tuned sensors at equal diffusion?           | finite-volume solver gives a shock-capturing baseline on the same fixtures (Sod, Lax, Shu-Osher, Leblanc, strong shock, DMR)                                                |
| 2   | Learned equilibria/collisions drift out of thermodynamic consistency over long rollouts | Build conservation and entropy structure into learned closure instead of penalizing                                                     | How far in time and Ma does a structure-preserving learned closure stay stable?        | learned closure already has the exponential (Levermore-form) closure                                                                                                        |
| 3   | LES closures see only filtered macroscopic fields                                       | Closures that also see mesoscopic (non-equilibrium) moments                                                                             | Does a closure with mesoscopic inputs beat a macroscopic-only one at equal resolution? | The distribution is kept at every coarse-graining tier (HIT, Kolmogorov, Taylor-Green)                                                                                      |
| 4   | LBM is explicit and tied to the lattice/acoustic CFL                                    | Learned coarse propagator with a fine-tier correction (Parareal-like)                                                                   | Speedup at fixed error; where does the coarse propagator break (shocks, interfaces)?   | Tiers + differentiable training                                                                                                                                             |
| 5   | Sharp interfaces give staircase and sub-cell timing errors                              | Study interface accuracy against the exact layered half-space reference; learned interface correction                                   | Convergence order at interfaces; can a correction restore second order?                | `neurde/reference/` analytic acoustic field; the gap corrections ("The gaps", `docs/kinetic-theory/physics.qmd`); open issue `acoustic_layers_slower_than_half_the_lattice` |
| 6   | Curved walls lose accuracy (bounce-back, IBM)                                           | Systematic wall-treatment comparison (bounce-back, interpolated, IBM) on the Ma 2 cylinder / NACA 0012; learned wall closure            | Best force accuracy (Cd, standoff, surface pressure) per cell?                         | Cases and issues already exist (`continuum_ibm`)                                                                                                                            |
| 7   | Grid/lattice choice is manual and silently wrong                                        | Error-aware `optimize_grid`; non-equilibrium magnitude as an a posteriori resolution indicator                                          | Does ‖f − f_eq‖ predict local discretization error well enough to drive refinement?    | `optimize_grid` preprocessing app                                                                                                                                           |
| 8   | Kinetic MHD and the ∇·B constraint; the physics runs in 3D (`mhd/vortex_3d`)            | Div-B control in the kinetic formulation (Orszag-Tang and the 3D vortex)                                                                | —                                                                                      | Physics infrastructure is modular                                                                                                                                           |

Picks: #1 + #2 (highest payoff for effort), #3 (most novel, uses the distribution), #5 (most
defensible, analytic reference).

## 2. Hypersonic limits (_recollection_)

Two separate limits: **numerical** (stable, positive; very high for a perfect gas) and
**physical** (the model stops being true; arrives much sooner). "Hypersonic" is Ma > 5; for air in
flight γ = 1.4 fails around Ma 5-8, so a perfect-gas Ma 20 run is a numerical benchmark, not a
prediction.

| Effect (air)           | Rough onset                              |
| ---------------------- | ---------------------------------------- |
| Vibrational excitation | T ≳ 800 K, Ma ≈ 4-5                      |
| O₂ / N₂ dissociation   | T ≳ 2000 K / 4000 K                      |
| Ionization, radiation  | T ≳ 9000 K, Ma ≳ 15                      |
| Continuum breakdown    | Kn ≳ 0.01 (slip), ≳ 0.1 (DSMC territory) |

Post-normal-shock ratios for γ = 1.4 (computed): T₂/T₁ ≈ 20 at Ma 10, ≈ 79 at Ma 20;
p₂/p₁ ≈ 116 at Ma 10, ≈ 466 at Ma 20; density ratio caps at 6.

Numerical limits in continuum CFD: carbuncle (Roe/HLLC on grid-aligned bow shocks; fixes are
HLLE/AUSM+-up/rotated solvers/H-correction/shock fitting), wall-heating error (often tens of
percent), loss of positivity (Zhang-Shu limiters; astrophysics runs Ma 100-2000 jets), and
**kinetic-energy cancellation** (KE/internal ≈ 0.28·Ma², about 2800 at Ma 100, so recovering T
from total energy loses digits; fp64 is needed).

Kinetic specifics: standard LBM is limited to Ma ≲ 0.3; higher-order/entropic compressible
lattices and the finite-volume solver report shock cases up to the low single digits (as recalled); **Grad-13 has no
continuous shock structure above Ma ≈ 1.65** (R13/hyperbolic-moment variants push this higher);
Navier-Stokes mispredicts shock structure above Ma ≈ 2-3; GKS/UGKS/DUGKS are the established
carbuncle-resistant kinetic route across Kn.

Ladder for Neurde (from the Ma 2 cylinder): Ma 3 → 5 (Cd, standoff, stagnation pressure vs
Rankine-Hugoniot and standoff correlations) → Ma 8-10 perfect gas in fp64 (carbuncle, wall
heating) → Ma 10-20 stress test (lattice, closure, positivity; the map of failure points is
itself a result) → only then real-gas or rarefied physics. Real-gas internal energy likely
enters through the G population (Rykov-style); not verified in the repo.

## 3. Learned and symbolic limiters

### Prior work

- Nguyen-Fotiadis, McKerns, Sornborger, _Machine learning changes the rules for flux limiters_,
  Phys. Fluids **34** (2022) and _Probabilistic flux limiters_, Phys. Fluids **37**, 046112
  (2025; Chiodi, Livescu coauthors). 1D viscous Burgers only; φ(r) piecewise linear with K
  segments fit by linear least squares; the probabilistic version draws one of up to 3 limiters
  per flux evaluation. Learned limiters lie **outside** the second-order TVD region yet beat
  van Leer / van Albada 2. Euler/NS listed as ongoing work.
- Huang, Sebastian, Viswanathan, _Learning second-order TVD flux limiters using differentiable
  solvers_, arXiv:2503.09625. NN output as a convex mix of minmod and superbee (TVD by
  construction); advection, Burgers, 1D Euler, OpenFOAM integration. Trained on advection it
  generalizes; it converges to superbee on Burgers; the learned slope at r = 1 is exactly 0.5; the
  symmetry φ(r)/r = φ(1/r) emerged from data. Their critique of Nguyen-Fotiadis: the learned
  limiter is first order and diffusive. They cite Schwarz et al. (slope limiter via DL and RL),
  **not yet read**.
- Searches found no symbolic-regression limiter paper and no learned limiter for a kinetic /
  finite-volume scheme. GKS/DUGKS also use limiters, so "kinetic" is broader than the finite-volume solver.

### Where limiters live in Neurde (_verified_)

- `neurde/solver/finite_volume/transport/flux_read.py`: `k3_phi`, the K3-TVD limiter of Reyhanian,
  Dorschner & Karlin (Comput. Fluids **263**, 105947 (2023)), `Φ(r) = max[0, min(8r, 1, 2/(r−1))]`,
  on the flux read of the semi-Lagrangian transport (`limiter: k3_tvd`; the preset
  `semi_lagrangian` has none). The flux read conserves by construction: one flux per face, which the
  cell it leaves loses and the cell it enters gains. A learned limiter must be conservative by
  construction too.
- Measured when the semi-Lagrangian transport became the flux read (`git show 8d93d0089`; the numbers
  are in its message, the shear wave also in [realizability_edges.md](realizability_edges.md), Open): the
  K3-TVD function is no better than none on the gas benches once the realizability limiter holds the
  cells in the set (Sod 2.35e-3 against 2.40e-3, Lax 8.96e-3 against 1.04e-2, strong shock 2.41e-2
  against 2.72e-2), and it makes a shear wave of uniform density decay at 1.83 times the viscous
  rate (1.01 without it), because it follows the differences of the zeroth moment alone. It is better only on
  the oblique tube (8.09e-3 against 8.46e-3). The limiter a learned one has to beat is therefore weak on
  these benches; the case for a learned one is a function of more than `r`.
- DUGKS MUSCL slopes go through `SlopeLimiter.limit` (`neurde/utils/limiters.py`),
  called from `neurde/solver/finite_volume/transport/dugks/face_pass/component.py`; the policy default is
  `van_leer` (`neurde/config/finite_volume_policy_models.py`).

### Pipeline: learn, distill, derive

1. **Learn with structure.** Parametrize Φ with Φ(r ≤ 0) = 0, Φ(1) = 1, the flux-read form
   (conservative by construction), and Φ(r)/r = Φ(1/r). Train end to end on a rollout loss against the
   coarse-grained fine tier (not a one-step loss, which is what pushed Nguyen-Fotiadis outside
   the TVD region). Start with 1D K3 transport (top hat, jump), then Sod / Shu-Osher in the finite-volume solver.
   Differentiability through the solver is available (learned closure already trains through it).
2. **Distill** with PySR on the learned function (no pointwise "optimal limiter" label exists;
   the limiter is defined by its effect on a rollout). The expression can be exported to PyTorch
   and its constants fine-tuned by gradient in the rollout.
3. **Test OOD**: Mach sweep, 2D cylinder; report a complexity-vs-error Pareto front.
4. **Derive**: modified-equation analysis (sympy) for effective dissipation/dispersion; Sweby
   region membership; Φ′(1) = ½ for second order; ablate terms (upwinding at small r, steepening
   in the middle, clipping at large r); compare the small-r slope to the coarsening factor
   (Nguyen-Fotiadis found b₁ ≈ coarse-graining factor).

Two Neurde-specific angles (_hypotheses_):

- **Kinetic features as inputs.** Φ(r, ‖f − f_eq‖/ρ) or Φ(r, local Kn). Classical limiters see
  only r.
- **Courant dependence.** The flux a node carries is the integral of the limited profile over
  the interval it sweeps, set by its Courant number, but Φ sees only r (`flux_read.py`); try Φ(r, σ). (CFL-dependent limiters may exist; check.)

Risks: SR will rediscover van Leer/superbee on scalar problems (a sanity check, not a result);
no TVD theory for Euler systems, so claims rest on tests; the expression must run in fp64; the
learned limiter must stay conservative.

### Tooling (_verified_, 2026-10-12)

- Project `.venv` has PySR **1.5.10** (transitive in `uv.lock`, not in `pyproject.toml`).
  Smoke test: van Leer sampled on r ∈ [0, 6] is recovered as `(x0 + x0)/(x0 + 0.99999994)` (loss
  2e-15); `.pytorch()` export works.
- PySR **2.7.0** in a throwaway env (`uv venv`, `uv pip install "pysr>=2.3"`; ~1.3 GB with the
  Julia backend; deleted afterwards). Fitting `k3_phi` on r ∈ [−1, 12] with operators
  `{1: [abs], 2: [+,-,*,/,min,max], 3: [clamp]}`, 40 iterations, serial, deterministic:
  `clamp(r, 0, 2.5888) / max(0.1250, r)` at complexity 8, loss 1.3e-3. It recovers the 1/8
  breakpoint and the plateau; the tail is approximated by c/r instead of 2/(r−1).
- PySR 2.0 features that matter (release notes): arity-keyed `operators` with ternary `clamp`,
  `fma`, `muladd`; `guesses` that seed known expressions (seed with `k3_phi`, van Leer,
  superbee); v2.3 seeds template parameters through guesses. Template expressions (older) can
  enforce the Sweby symmetry: `Φ(r) = g(r) + r·g(1/r)` satisfies Φ(r)/r = Φ(1/r) for any g.

## 4. Discovered closed-form closures (Jakhar, Guan, Hassanzadeh)

Source: _Analytical and AI-Discovered Stable, Accurate, and Generalizable Subgrid-Scale Closure
for Geophysical Turbulence_, Phys. Rev. Lett. **136**, 064201 (2026). Code:
`github.com/jakharkaran/EqsDiscovery_2DTurbulence`, solver `envfluids/py2d`; data on Zenodo
(10.5281/zenodo.17173020).

**What they do (_verified_, read).** Sparse Bayesian regression (RVM, not PySR) over a
930-term library of Galilean-invariant products of velocity/vorticity/strain derivatives
(order up to 8, arbitrary-precision FFT derivatives), from 100 filtered-DNS snapshots of 2D
turbulence. Reconstruction accuracy alone always selects NGM2 (2nd-order Taylor gradient model),
which is accurate a priori but has zero interscale energy transfer and an unstable LES. Adding
**interscale energy transfer (diffusion and backscatter) to the selection criterion** moves the
L-curve elbow to NGM4 (the next Taylor term), which is stable and accurate; coefficients depend
only on the filter width Δ, not on Re. Limits: 2D incompressible; stable only if the LES
resolves ≳ 80% of DNS enstrophy; in under-resolved implicit-LES regimes it is a diagnostic only.

**Lesson.** A priori accuracy does not give a posteriori stability; the functional selection
criterion is itself the contribution, and it is domain-specific.

### Mapping to Neurde

- **Turbulence (closest fit).** Coarse-graining tiers play the role of FDNS. A stress closure
  enters LBM as a body force −∇·τ; backscatter means locally negative effective viscosity, which a
  BGK τ cannot express, so it has to go through the forcing system (not yet checked how).
- **Closed-form filtered equilibrium (_hypothesis_).** "Filtered nonlinear function minus
  function of filtered field" should have an NGM-like leading-order Taylor structure; if so a
  closed-form learned closure twin can be derived symbolically (sympy) from the Maxwellian and discovery
  checks whether extra terms are needed.
- **Strong non-equilibrium (_hypothesis_, our analogy).** NGM2 (accurate, unstable) resembles
  the Burnett equations (2nd-order Knudsen expansion, Bobylev instability). Discover a
  closed-form moment closure from 1D shock-structure data (DUGKS/BGK/DSMC, Ma 2-10) with an
  entropy-production (H-theorem) criterion; compare with Grad-13 and R13.
- **Engineering correlations.** Few-variable relations (standoff, stagnation heating, Cd vs Ma
  on the cylinder) suit PySR better than a big-library RVM.

### Where it will not transfer directly

1. Shocks are not Taylor-expandable (gradients ~ 1/Δ), so a polynomial gradient library fails
   exactly where hypersonics is interesting. Shocks need non-analytic terms (min, max, clamp,
   sensors); hybrid: sparse regression for smooth regions, symbolic regression for shock sensing.
2. Hypersonic LES is mostly implicit LES, where the authors say the closure is diagnostic only.
3. Derivatives: 4th-order derivatives from lattice/FV data are noisy; use periodic
   spectral-friendly cases (doubly periodic, HIT). Check which filter `coarse_grain` uses.
4. The criterion is per domain:

   | Domain                 | Functional criterion                                                 |
   | ---------------------- | -------------------------------------------------------------------- |
   | Turbulence closure     | interscale energy (and enstrophy) transfer, incl. backscatter        |
   | Kinetic moment closure | entropy production ≥ 0 (H-theorem)                                   |
   | Shocks / limiters      | Rankine-Hugoniot consistency, positivity, conservation, monotonicity |

5. RVM gives uncertainty and an L-curve on a fixed library and handles tensor structure; PySR is
   open-ended, scalar-output, and has no built-in uncertainty. A field-level criterion is awkward
   inside a PySR loss, so generate the PySR Pareto front on reconstruction error and rank
   candidates with the physics criterion afterwards.

### Experiment tiers

| Tier | Experiment                                                                                            | Risk   | Payoff                                             |
| ---- | ----------------------------------------------------------------------------------------------------- | ------ | -------------------------------------------------- |
| A    | Reproduce NGM2 → NGM4 on Neurde 2D turbulence data; drive a Neurde LES                                | Low    | Validates pipeline, exercises the LBM forcing path |
| B    | Compressible HIT / Taylor-Green: SGS stress and heat flux, dilatation and ∇ρ, ∇T terms in the library | Medium | First compressible discovery result                |
| C    | Closed-form filtered equilibrium; Burnett-style closure from 1D shocks with the H-theorem criterion   | Higher | Most novel, kinetic-native                         |
| D    | PySR correlations (standoff, heating, Cd vs Ma) and limiters (section 3)                              | Low    | Quick, publishable-sized                           |

Suggested order: A and D in parallel; B and C once the criterion question is settled.

## 5. Open questions

- Where the PySR 2.x env lives (separate env vs optional extra); the project `.venv` pins 1.5.10.
- Training loss for limiters: rollout loss (preferred) vs one-step.
- Which filter `coarse_grain` applies, and whether it gives accurate high-order derivatives.
- How a stress-divergence (and backscatter) closure enters the LBM step through the forcing system.
- Whether F/G populations can carry vibrational/rotational energy (Rykov-style) for real-gas work.
- Read Schwarz et al. (RL/DL slope limiter) and do a systematic novelty search before claiming
  novelty for any of the above.
- Which tier to start with.
