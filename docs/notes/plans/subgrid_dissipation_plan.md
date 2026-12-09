---
kind: plan
area: models
status: partial
opened: 2026-10-13
---

# Subgrid dissipation with a learned collision scale: plan

**Status:** partial (2026-10-13). Stage 0 is done (results below); the Stage 1 baselines are built (the closures of
`docs/lattice-boltzmann/eddy-viscosity.qmd`, the KBC and regularized collisions of `docs/lattice-boltzmann/collisions.qmd`) and
partly measured, on 3-D Taylor-Green; Stages 2-6 are not started. Context: the ICML draft
`NeurdeDEQ` (entropically stabilised learned closure), the teacher EDA in
[stability_training_loss_gradients.md](../research/stability_training_loss_gradients.md), and the ELBM review
in [elbm_review_ideas.md](../research/elbm_review_ideas.md).

## Goal

A learned closure that makes a _coarse_ lattice reproduce the statistics of the filtered fine solution: energy and
enstrophy spectra, their decay, the dissipation rate, vorticity PDFs, and stability of long rollouts. The unit of success
is a statistic against an a-priori reference and against the standard closures, not pointwise `alpha` and not pointwise
vorticity on a chaotic trajectory.

## Definitions used throughout

- `alpha` and eddy viscosity are one-to-one: the collision relaxes with `tau_eff = 2 tau / alpha`, so
  `nu_eff = c_s^2 (2 tau / alpha - 1/2)` and `nu_t = nu_eff - nu`. To first order `nu_t / nu = -tau (alpha - 2) / (2 (tau - 1/2))`.
  `alpha < 2` dissipates, `alpha > 2` is backscatter. A scalar `alpha` moves the shear relaxation and the
  non-hydrodynamic ("ghost") relaxation together; KBC and regularized collisions treat them separately.
- Acoustic scaling at fixed `Re`, `Ma`: `nu_lb = Ma c_s N / Re`, so `tau - 1/2` and the cell Reynolds number `Re / N` are

  | N   | `tau - 1/2` | cell Re |
  | --- | ----------- | ------- |
  | 512 | 1.8e-3      | 98      |
  | 256 | 8.9e-4      | 195     |
  | 128 | 4.4e-4      | 391     |
  | 64  | 2.2e-4      | 781     |
  | 32  | 1.1e-4      | 1562    |

  A cell Re of 10-50 needs `alpha` of about 1.94-1.99, i.e. `|alpha - 2|` of 0.01-0.07, one to two orders above anything
  in the 256^2 teacher (`|alpha - 2| <= 1.5e-3`). Back-of-envelope; replace with the measured subgrid dissipation (stage 3).

- The flow is 2D: enstrophy cascades forward and energy inversely, so the diagnostics are the enstrophy spectrum and flux
  and the large-scale energy, not a `k^(-5/3)` range.

## Stages

**0. Resolution ladder (the first experiment).** The `doubly_periodic/shear_layer` case at
`N = 256, 128, 64, 32` with the shipped entropic stabilizer, against the 256^2 run coarsened to the same grids.

- Runs: 10000 / 5000 / 2500 / 1250 steps (the same 2.26 convective times), `launch=local_cuda`, fp64,
  `io=hdf5_async_compression` (blosc2 zstd level 1, async writer). 256^2 saves every 2nd step, the others every step.
- Reference: `neurde.apps.coarse_grain` spatial box mean of the saved 256 steps (`temporal_factor=1`: the 256 file saves
  every 2nd step, so a time mean would average empty slots); vorticity recomputed from the coarse velocity.
  Coarse step `k` is compared with fine step `r k` (r = 256 / N), the same instant.
- Metrics, vorticity recomputed from `u` by the same operator in both: kinetic energy and enstrophy against time,
  shell-binned energy and enstrophy spectra at 0.5 / 1.5 / 2.2 convective times, vorticity PDF and kurtosis,
  relative `L2` vorticity error against time, maximum `|u|` and minimum density (blow-up time), and the `alpha`
  statistics of each run (mean, fraction below 2, quantiles of `|alpha - 2|`).
- Known caveats: the coarse initial condition is a point sample of the `tanh` profile, the reference a box mean
  (a mismatch at `t = 0`; the shear layer is 0.4 cells wide at N = 32); one initial condition; the horizon is 2.3
  convective times.
- Answers: where the entropic ELBM collapses, how much dissipation it supplies at each N, and the gap to the filtered
  reference that a closure has to close.

**Stage 0 results (2026-10-13, one initial condition, fp64).** Scripts, figures and the summary file: a probe that is not part of the repository. Data: `datasets/doubly_periodic/.../` (256^2 run 29 GB with its
128/64/32 coarsened tiers 2.4 / 0.6 / 0.2 GB; the three coarse simulations 7.5 G / 1.0 G / 0.13 G).

- **The ELBM does not collapse at any N**, down to 32^2 at `Re = 50000` (`max|u| <= 0.116`, `rho_min >= 0.96`, all
  finite). It is wrong, not unstable. Correction to the draft's premise as we first read it.
- Wrong in _where_ the energy goes. Total kinetic energy against the filtered 256 run is 0.999 / 0.985 / 0.929 at
  N = 128 / 64 / 32 (t = 1.5), but enstrophy is 1.17 / 1.32 / 1.63 times the reference, and the energy at `k > N/4` is
  0.66 / 1.29 / 5.5 times (t = 1.5). Grid-scale noise piles up while the large scales decay: a missing dissipation at
  the cut-off, not a wrong total.
- Spurious structure: at 128^2 the shear layer rolls up into four vortices where the reference has two; at 64^2 and
  32^2 it is noise-dominated. Pointwise vorticity error reaches 1 by t of about 1 (0.07 at t = 0 for 128, 0.2 and 0.4-0.8 for
  64 and 32: the point-sampled initial condition against a box-filtered reference), so it is not a usable loss.
- The ELBM supplies dissipation that grows as the grid coarsens: `99%` of `|alpha - 2|` is 2.4e-3 / 1.1e-2 / 3.5e-2
  (3e-4 at 256 in this run's last frames); mean `nu_t / nu` is 0.013 / 0.25 / 1.6. Equally many cells have
  `alpha > 2`: `nu_eff < 0` in 1.6 % / 37 % / 47 % of cells, because `tau - 1/2` is so small that
  `alpha > 4 tau` is a deviation of 1e-4 to 4e-4. The ELBM here is a noisy, zero-mean, sign-indefinite `nu_t`
  (frame-mean `alpha - 2` alternates by +-4e-3 at 32^2 until t of about 1.2), not a one-signed eddy viscosity.
- Not readable: the dissipation-rate panel (`-dE/dt - nu <omega^2>` is dominated by period-2 ringing); a shell-binned
  spectral flux replaces it in the next pass. The `D_ratio_int` numbers in the summary file are noise.
- Caveats: one initial condition; the horizon is 2.26 convective times; the 256^2 run is itself the entropic physics.

**1. Baselines on the ladder.** BGK, ELBM (stage 0), Smagorinsky / WALE / Vreman / sigma / the local dynamic gradient Smagorinsky model (`docs/lattice-boltzmann/eddy-viscosity.qmd`; the
doubly periodic ladder is 2-D, where it adds little; the 3-D Taylor–Green sweep of the same page is a first measured Stage 1 on
one flow: on BGK a closure rescues $64^3$ and is not needed at $128^3$, on `regularized` or KBC it only adds dissipation) as a `tau` modification,
regularized LBM (stress projected, ghost modes removed) with and without Smagorinsky, KBC (`kbc`, `kbc_central`;
`docs/lattice-boltzmann/collisions.qmd`: they complete the doubly periodic case at 32^2 to 128^2 for 3000 steps, so
stability is no longer the discriminator, and whether they dissipate the right amount is the Stage 1 question). This is the bar,
and the control for whether a learned `alpha` is a dissipation closure or a ghost-mode damper.

**2. Reference data.** 512^2 runs (and a ladder of filters) over several initial conditions (perturbation phase and
amplitude, `lambda`) and Reynolds numbers; coarse references by box mean of velocity, and of the populations where the
a-priori study needs them. Splits by initial condition and by Reynolds number, never by time of one run.

**3. A-priori study.** From filtered fine data: the subgrid stress `tau_ij`, `eps_sgs = -tau_ij S_ij` and the `nu_t` it implies, per
cell and block-averaged; how predictable they are from the coarse state (strain, `m3`, `sqrt(M2)`, signed `F_neq`).
If they are not predictable from local coarse features, no training choice fixes it.

**4. A-priori training.** A `nu_t` head (chart coordinate, `alpha` constrained by the population-positivity ceiling) trained
on block-averaged dissipation or spectral flux. Not the teacher's `alpha`, whose range does not reach the operating range.

**5. A-posteriori fine-tuning.** Short differentiable rollouts (inside the predictability horizon), losses on windowed
statistics (shell spectra in log space, enstrophy spectrum, `eps(t)`, vorticity PDF quantiles) over several initial
conditions; pointwise vorticity only for the first few eddy turnovers. Truncated or sparse backpropagation as in IPTA,
with gradient clipping on robust statistics.

**6. Protocol.** Checkpoint rule fixed in advance (EMA or last step), several seeds with their spread, held-out initial
conditions and Reynolds numbers, and the stage-1 baselines in every table.

## What the draft claims, and what the plan has to settle

- "Exactly enforces the Second Law" against a soft `R_H` term; and a DEQ that converges to the entropy root, which is
  the ELBM `alpha` that collapses at 128^2. The learned `alpha` works because it is not that root.
- The `alpha` pretraining target is the 256^2 ELBM (nearly resolved), far from the 64-128 operating range.
- Evaluation is qualitative vorticity snapshots; no spectra, decay curves or error against time; the test set is the
  second half of the same trajectory.
- No LES, MRT / KBC or regularized baselines; only the ELBM that generated the data.
- Loss weights, the space-and-time box filter and the subsampling are unspecified, so the numbers cannot be reproduced
  from the text; the old results came from code since found wrong.
- The `alpha` convention: more dissipation is `alpha < 2` in the code (`tau_eff = 2 tau / alpha`).

## Other regimes: 3-D, MHD, compressible

The plan above covers only the 2-D incompressible case (enstrophy forward, energy inverse). The
other regimes change which calibrated baselines are meaningful and what to measure; each statement
is a literature expectation to check on the case, not a result of this repo.

- **3-D to 2-D.** Smagorinsky constants `C_s` ~ 0.1-0.17 are calibrated for a forward energy
  cascade and do not carry to 2-D incompressible flow. Judge a 2-D closure on the enstrophy
  spectrum and flux; the relevant dissipative scale is the enstrophy one, not Kolmogorov's.
- **2-D MHD.** Energy cascades forward (like 3-D) while the mean-square magnetic potential goes
  inverse; current sheets make small scales intermittent. Hydrodynamic SGS models have no SGS
  Lorentz force or EMF term.
- **Compressible 2-D.** Enstrophy is not conserved (dilatation, baroclinic terms) and at higher
  Mach shocks push toward a forward cascade.
- **RANS** gives a mean field and is the wrong yardstick on a periodic box; it matters on
  wall-bounded or separated cases.
- **Collision-closure scope in the code:** `tau_eff = tau + nu_t/theta` is consistent for one
  isothermal population only, so a compressible or MHD closure needs its own design
  ([turbulence](../../lattice-boltzmann/eddy-viscosity.qmd), "Smagorinsky").
