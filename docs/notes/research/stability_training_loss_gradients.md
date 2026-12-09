---
kind: research
area: training
status: measured
opened: 2026-10-13
---

# Stability / solver training losses: gradient behaviour and precision

**Status:** measured (2026-10-13). Slice B (the front end, the output chart and the precision policy) is built and
documented in `docs/learned-closures/stabilizer-learned.qmd` ("Departure-moment features and an MLP baseline", "Front end and output chart of a
learned model"). Open: the gradient-norm hypothesis and the steps under "To try", the explosion of `native_deq` under the chart
("Status after slice B"), the `weighted_mse` scale, and the design question on what the hints and the alpha target are for.
Measured on `doubly_periodic/Re-50k_Ma-1en1_l-80_eps-5en2_r0-1`
(256², analytic entropic F closure, `entropy_root_deq`), fp64 teacher of 3000 steps. Scripts and raw rows: a probe that is not part of the repository. The precision study:
[precision_below_fp64.md](precision_below_fp64.md).

## What is observed

1. **`train/grad_norm` is not the decaying curve one expects.** 300-step run (one reading every 20 steps,
   15 points): between 0.009 and 3.7, roughly bimodal (about 0.03-0.07 against 1.1-1.5); second-half mean
   1.12, first-half mean 0.29, while the loss fell about 4x. The adaptive gradient clipper's tracked
   statistics are therefore not stationary.
2. **The loss alone is not that spiky.** Gradient of each loss with respect to the prediction at an
   untrained alpha = 2, 40 frames (steps 20-2999), target RMS spanning 50x:

   | loss                            | max/min of \|g\| | cv   | top-1% share of \|g\|^2 |
   | ------------------------------- | ---------------- | ---- | ----------------------- |
   | `weighted_mse` (shipped)        | 5.4              | 0.55 | 0.39                    |
   | RMS-normalised, w = 1           | 50               | 1.2  | 0.22                    |
   | fixed-scale MSE                 | 50               | 0.94 | 0.22                    |
   | fixed-scale Huber               | 10.5             | 0.45 | 0.15                    |
   | asinh of the residual, c = 1e-5 | 2.1              | 0.16 | 0.03                    |

   The 1/RMS normalisation and the `1 + w_non_bgk |delta|` weight cancel partly.

3. **DEQ cost grows with training.** Step time of the stability run rose 100 -> 227 ms (bf16 arm) and
   3.7 -> 10 s (fp64 arm) over 300 steps: Broyden iterations go from about 2 to 18.

## Hypothesis (not yet measured)

The 400x swing in `grad_norm` is mostly model-side: as the learned map becomes less contractive, the
implicit backward solve `(I - J)^-1` amplifies gradients. Evidence is the loss-side spread (5x) against the
observed spread (400x) and the iteration growth over the same steps.

## To try, in order

1. Log `deq_info["nstep"]` and a Hutchinson estimate of the spectral radius of `J` (the `jac_reg` machinery
   exists) next to `grad_norm`; check the correlation.
2. A/B the asinh-residual loss (`asinh((pred - target) / c)^2`, `c` tied to the fitted per-group scale)
   against `weighted_mse`, same batches, 100 steps. It is quadratic below `c` and logarithmic above, so a few
   tail cells cannot own the update, and it needs no `w_non_bgk`.
3. Clip on robust statistics of `log ||g||` (median / MAD) instead of an EMA z-score on the norm.

Caveats: the probe is one point (untrained prediction), loss only; `c = 1e-5` was a guess.

## Solver losses (same study)

- At 2-step rollouts `relative_spectral_error` is the whole loss (valid 2.07 = 1.34 + 0.45 + 0.28; every
  other term about 1e-9). It is `log(|FFT| + eps)` with `eps = dtype_eps`, a noise-floor measure at short
  horizons, so its value moves with dtype (2.07 in fp64, 9.7 with the shipped AMP path, 16 in fp32) and its
  local alpha information is lost. Judge precision effects on the physical terms.
- Its transform is a dense DFT by `tensordot` with sine and cosine matrices (about 6% of a 15-step AMP
  solver step in fp64 GEMMs); `torch.fft` would do the same work in O(N log N).
- `thermo_second_law` in solver mode (`neurde/evaluation/metrics/thermodynamic.py`) scores the collision of every step of a
  rollout: the forecast holds `F_collided` for each step (a variable that the forecast records and a file does not), and
  the populations before step `t` are the recorded `F` of step `t-1`, or the batch's `F` before the first step. A
  forecast of spaced steps holds no state before most of its collisions, and the term scores only the consecutive ones.
  A term that left the first collision out would be `T/(T-1)` times larger when that collision does not violate H, and
  its gradient through the DEQ's absolute-tolerance adjoint solve would be larger by more, because that solve is not
  linear in the incoming gradient.
- `feat/loss-balancing` has the grad-norm family calibration (`loss_calibration=grad_norm`), a mask for BGK
  samples and dssim; its note `docs/issues/elbm_alpha_objective.md` (on that branch only) records the Gate A / Gate B history.

## Cost of the DEQ Jacobian regularizer (`jac_reg`)

`entropy_root_deq`, f64 physics + AMP, batch 16 at 256², steady steps (`task.train.loss.jac_reg.*`):

| setting                                                                         | ms/step | peak GPU MiB |
| ------------------------------------------------------------------------------- | ------- | ------------ |
| `enabled=false`                                                                 | 139     | 5224         |
| `every_n_steps=1`, `monitor_only=true` (capture and value, no penalty backward) | 160     | 7626         |
| `every_n_steps=1` (penalty in the loss)                                         | 391     | 7626         |

The capture (one extra differentiable map evaluation, run through the eager copy because compile cannot
double-backward) is +15% time and +46% peak memory; the double backward through the penalty is the other
+150%. At the shipped `every_n_steps=100` the average cost is about +2.5 ms/step, but every 100th step pays
the full 250 ms and the memory peak, so peak memory (not time) is what it costs in practice. The peak-memory
column of the results of a probe that is not part of the repository includes that step-0 capture and is about 2.4 GiB too high
for the shipped AMP arm (steady 5.2 GiB).

Cheaper routes, none measured yet: a secant (finite-difference) Lipschitz penalty from the evaluation the
model already makes at the fixed point (one extra map forward, ordinary backward, no eager swap, runs every
step); a Jacobian-free or truncated adjoint instead of the adjoint solve, which removes the
`(I - J)^-1` amplification at its source; the estimate kept as a monitor only (spectral radius by power
iteration, no graph).

## NativeDEQ findings (2026-10-13, `feat/native_deq`)

- **The adjoint is close to the identity so far.** Over 300 steps `adjoint: jacobian_free` gives the
  same `grad_norm` to three digits as `adjoint: broyden` (and `neumann`), so `(I - J^T)^-1 ~ I`: the
  Jacobian of the map in `y` is tiny (below). The solve still needs 4-18 iterations because the _hints_ depend
  strongly on `y`.
- **The backward pass leaves the hints out.** The hints (entropy residual, Newton direction) are computed
  under `no_grad`, so `J` is the Jacobian of the network in `tanh(y)` alone, while the forward fixed point
  includes the hints' response to `y`. The implicit gradient is therefore that of a map with frozen hints,
  not the gradient of `y*(theta)`. This is the same in `entropy_root_deq`. To measure: the spectral radius
  of the full Jacobian (hints differentiable) against `J`, and the gradient from differentiating the
  hints against the shipped one. If they differ, training the full thing is a different (more expensive)
  model.
- **Cost of the penalty.** `jac_reg` every step: torchdeq 392-465 ms/step, 7.6 GiB; the secant estimate
  inside `native_deq` 90-133 ms/step, 3.3 GiB. Its value is `||J||_F^2 / d` ~ 1e-10 throughout the 300 steps
  (state rms 1e-5 to 9e-5; the probe is `epsilon = 1e-2`), i.e. entries of `J` of order 1e-5: the penalty has
  nothing to penalise at this stage, and the map is contractive by a factor of 1e5. Whether it matters later in
  a long run, or with the hints differentiable, is not measured.

## Open design question: what the physics hints and the α target are for

To be thought through before the hints or the `weighted_mse` target are touched again (Alex, 2026-10-13):

- α is not a physical quantity. It is one, noisy, root of the ELBM entropy balance, and near equilibrium the
  root is ill-conditioned (the "why α is erratic" section of `docs/learned-closures/stabilizer-numeric.qmd`). A model trained to
  reproduce it is trained to reproduce a numerical artefact of the solver that cannot run at the resolutions
  of interest.
- The purpose of the model is the opposite: to dissipate energy at low resolution where the traditional ELBM
  cannot, so what it should be judged on is the dissipation it produces (spectra, energy decay, stability of
  rollouts: the `train_solver` objective), not how close its α is to a root. Fitting α (`weighted_mse` on
  `stability_scale`, a sharper adjoint, a better solve of the fixed point) may improve the wrong thing.
- Consequences to weigh: the hints are the entropy balance's own geometry, so they pull the learned α toward
  that root by construction, and the implicit gradient ignores their response to `y` (see above). Whether the
  hints are the right input for a model that should _not_ match the root, whether the stage-1 α regression is
  a useful initialisation or a trap, and whether differentiating through the hints is worth anything, are
  one question, not three. The NativeDEQ work (`feat/native_deq`) makes the solve fast; it does not answer it.

### Reading of the ELBM review (2026-10-13; `elbm_review_ideas.md`)

The review supports the concern: the entropy root is the _maximal_ admissible path length of an inequality (`Delta H <= 0`
holds for every `alpha` up to it), and in under-resolved flow it acts as a sign-indefinite subgrid viscosity. Proposed split
of the two uses of a learned stability model, to be confirmed:

1. **Accelerate exact ELBM** (target = the root; accuracy of `alpha` is the metric; DEQ / hints appropriate). Only worth it where the
   Newton solve is the cost.
2. **Learned subgrid dissipation at resolutions ELBM cannot hold** (target = the dissipation: spectra, energy decay, rollout
   stability, against a fine or coarse-grained teacher, not the same-resolution ELBM, whose root is what fails there). `alpha` is
   a parametrisation. The H-theorem enters as a constraint (a ceiling `alpha <= root`, or the `thermo_second_law` loss, which is
   the right term, scored on every step of a solver rollout), not as the thing to match. The physics-motivated inputs are
   the cancellation-free departure moments `a_n` (Eq. 60), i.e. strain invariants, with no fixed point to solve; a feed-forward
   model on them is the baseline the DEQ has to beat.

### Baseline on departure moments, and the case's regime (2026-10-13)

- `doubly_periodic/Re-50k_Ma-1en1` at 256^2 is nearly resolved: the teacher's `|alpha - 2|` is at most 1.3e-3
  (rms 3e-5 to 1.3e-4 over the run). The stabilizer barely acts here, so regressing `alpha` on this case is
  fitting a tiny correction to BGK. For the dissipation aim a coarser grid or higher Re (where `alpha` leaves
  `[1.99, 2.01]`) is needed, with a fine or coarse-grained teacher.
- A pointwise MLP on `departure_moments` (size and shape of the departure, 4 channels) reaches `weighted_mse`
  6e-5 in 600 steps / 75 s, falling monotonically, when its output window is `2 +- 1e-3`; `native_deq` sits at
  7e-5 to 1.7e-4, noisy. With wider windows the same features are far worse (4e-3, 2e-1, 8e1 for +-1e-2, +-5e-2,
  [1, 3]): the metric is dominated by the output chart. The representation (features and chart) matters more
  than the fixed-point structure; B2/B3 (front-end and `delta` chart) should be done once, for every model.
- The learning problem here is the regression of a deterministic function of `(F, Feq)` (the teacher is the numeric
  entropic root), so any learner with the right inputs and chart can fit it; that says nothing yet about
  dissipation.

### Status after slice B (2026-10-13, `37ee48fa0`)

Built and documented in `docs/learned-closures/stabilizer-learned.qmd`. Front end (fitted robust scales + asinh), output chart (`alpha = alpha_init + w tanh(s sinh(y)/w)`) and the
precision policy are in for every learned stability model. `mlp_departure` on the default `[1, 3]` interval reaches
a valid `weighted_mse` of 4.3e-5 (80 before the chart). `native_deq` does not learn with the chart, and the cause
is **not** the loss's normalisation as first assumed: `configs/recipe/train_stability/default.yaml` has `weighted_mse.scale:
1e-5` (still its value), a prefactor tuned for gradients in `alpha`-space; with the chart's slope `s ~ 1e-5` it compounds (grad norm
~1e-6, AdamW's eps 1e-8 then dominates). With `scale=1.0` the gradients are 0.2-0.5 and the valid loss starts to
fall (22 -> 17 in 150 steps), but from step ~150 the gradient norm explodes (1e3-5e4, clipping off): the
non-contractive adjoint of the hypothesis above. The scale belongs with the chart and should be re-derived, not
kept at 1e-5. Open: the explosion (clip on robust statistics of `log ||g||`, the secant penalty, `jacobian_free`).

## Teacher alpha: exploratory data analysis (2026-10-13)

`doubly_periodic/Re-50k` (256^2, 3000 steps, `tau - 1/2 = 8.9e-4`), `stability_scale` of the numeric entropic
teacher. `d = alpha - 2`; the viscosity moves by `d(nu)/nu = -tau d / (2 (tau - 1/2)) = -282 d`. Scripts, `.npz`
and figures (machine-local, from a probe that is not part of the repository; the teacher
is regenerated in 25 s with `neurde.apps.simulate ... ++case.discretization.temporal.grid=3000`).

**Amplitude and sparsity.**

- RMS of `d`: 7.7e-4 (step 20) -> 1.7e-5 (step 1500) -> 7e-5 (step 3000); median `|d|` 7e-7 .. 4e-5; RMS/MAD about 9.
  Median `|d|` is a 0.15 % viscosity change, RMS 0.9 %, 99th percentile 8 %, maximum 42 %.
- The top 1 % of cells hold 15-20 % of `sum d^2` before step 1000 and 50-63 % after step 1400 (top 0.1 %: 2 % -> 15-20 %).
  Every cell exceeds `1e-4` at some step: sparse per frame, not per cell.
- Under `weighted_mse` a BGK prediction costs 22-25 (x scale 1e-5 = 2.2e-4). On the valid split the top 1 % of
  cells make 87 % of that loss and the top 0.1 % make 44 %: the valid number is a few hundred cells per frame.
- Splits: train (frames 20-1800) is dominated by spin-up (RMS 1e-4, period-2 mode); valid and test are quiet and
  steady (RMS 3e-5 to 5e-5). One global chart scale (`s = 1.25e-5`, the train median `|d|`) puts the median
  `|y| = |asinh(d/s)|` at 1.2 on train and 0.22 on valid.

**What `alpha` is here.**

- The stored `alpha_t` is the series `2 - M3 / (3 M2)` of the departure moments of the populations at `t-1`
  (`e = (F - Feq)/Feq`, `w = Feq/rho`, `M_n = sum w e^n`): correlation 0.99999996, median relative error 8e-5, sign
  agreement 99.99 %. With `F_t` the correlation is 0.24, so `target_shift = 1` is right. Equivalently
  `d = -m3 sqrt(M2) / 3`: amplitude times skewness, a product of two features. The series comes from the entropy
  being even in the BGK mirror to second order; the cubic term moves the root off 2.
- `e` stays below 0.9 % everywhere. The Newton branch (`M2 > 2.2e-8`) covers 40 % of cells early and 98 % at
  the end. The exact `alpha` here costs one pass of moments: there is nothing to accelerate on this case.
- Macroscopic features alone do not determine it. Spearman with `|d|`: `|S|` 0.29, `|omega|` 0.27, `|u|` -0.26,
  `|grad rho|` 0.11 (per-frame range -0.4 .. +0.65; the relations are non-monotone, U-shaped in `|S|`). Departure
  features: `sqrt(M2)` 0.41, `|m3|` 0.70.
- Even the hydrodynamic part does not: fitting `f1 = -tau w rho Q:grad(u)` (fitted scale `-1.02 tau`) to `F_neq`,
  the non-Chapman-Enskog share of `||F_neq||^2` is 57 % at step 21, 6 % at 500 and about 1 % from 750; yet
  `alpha` computed from the strain alone correlates only 0.0-0.5 with the stored one. By lattice symmetry a pure
  strain departure has `m3 = 0` (checked on D2Q9: 1e-16 at `u = 0`, about 0.04 at `u = 0.05`; the data show
  `|m3|` up to 4), so `alpha` is built from cross terms with the small non-strain remainder. How much of that
  remainder is kinetic content and how much the error of the first-order fit is not separated.

**Sign flip and the period-2 mode.**

- Before step ~1000 `d` alternates sign every step (signed lag-1 correlation -0.94, lag-2 +0.82..+0.99); the frame
  mean of `alpha - 2` alternates by about +-3e-4 (+-8 % in viscosity per step, netting out over two). `|d|` is
  parity-blind (lag-2 correlation 0.905 > lag-1 0.87). From ~1500 the sign is steady.
- Cause: the non-hydrodynamic part of `F_neq` decays by `1 - 1/tau = -0.99646` per step, so it flips sign
  every step and has an e-fold time `1/(4 (tau - 1/2)) = 282` steps. The run starts at `F = Feq` (`alpha` at step 0
  is 2 to 4e-17) and the jump to the strain-consistent state rings. The predicted alternating amplitude
  `0.99646^t` matches the measured one to about 10 % over 1200 steps (3.1e-6 predicted, 3.5e-6 measured at step
  1011). The alternating part is 56 % of `||F_neq||^2` at step 21; the decay law puts its amplitude near 1e-7 by step 2000 (extrapolated from 3.5e-6 at step 1011; not measured).
- Consequences: features built from `|F - Feq|` erase the sign (use signed `m3`); `min_time_index` should be
  `n / (4 (tau - 1/2))` with `n` of 4-5 (about 1400 here), or the case should start from the strain-consistent
  `F = Feq + f1`; and the stabilizer's viscosity is not a clean reference during the ringing.

**Persistence in time and space.**

- `|d|` correlation: 0.87 at lag 1, 0.50 at 10, 0.39 at 100, 0.21 at 500; the run covers 0.68 convective times.
  3000 frames are a few dozen independent samples, and a time split shares its vortices between train and valid
  (leakage of structure) while differing in ghost amplitude (shift): a time-split valid loss is not a
  generalisation measure. Independent initial conditions (or Reynolds numbers) are needed for that.
- Space: anisotropic sheets along the shear layers (`|d|` autocorrelation 0.46 at 4 cells along one axis, 0.4-0.5
  at 30 cells along the other); fine acoustic striations radiate from the vortices later.
- Warm start: during the ringing `alpha_{t-1}` is anti-correlated with `alpha_t` (-0.94) while `alpha_{t-2}`
  correlates at +0.8..+0.99, so the DEQ's warm start from the previous step is worst early; a start from two steps
  back is untested.

**Implications.**

1. A model with the departure moments is fitting a closed-form product; any pipeline should reach the series
   floor (relative error ~1e-4). `mlp_departure` is at raw loss 4.3 against 22 for BGK: far from it. Use the
   formula as the oracle test of a training pipeline.
2. Regressing the teacher's `alpha` at this resolution says nothing about dissipation (it is `|d| <= 1.5e-3`,
   `e < 1 %`): consistent with the open design question above.
3. For large `e` the series fails; the next terms involve `M4`, `M5` (the `m4`, `m5` channels), and there `alpha`
   may be the wrong target (MRT / KBC-type collisions address the same regime numerically; to be compared before any
   learned replacement).
