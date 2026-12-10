---
kind: plan
area: lbm
status: proposed
opened: 2026-09-08
---

# Reaching a Kolmogorov inertial range in forced HIT

**Status:** proposed. Planned, not started. The shipped forced HIT cases are numerical
validation at \(Re=1000\); they do not show a \(k^{-5/3}\) range and are not
claimed to. This document sizes what would.

<!-- prettier-ignore-start -->
<!-- The math below uses underscores (Re_lambda, k_max); prettier's markdown
     formatter rewrites them as emphasis, so it is kept off this section. -->

## Measured starting point

The \(128^3\), 30000-step runs (see
[Mechanical Forcing](../../lattice-boltzmann/forcing.qmd)) give, tail-averaged over
the last 15000 steps. These numbers come from an unrecorded campaign, not from
the shipped cases: the shipped forced cases
(`simulations/homogeneous_isotropic_turbulence/Re-1k_Ma-1en1_{linear,random_modes}_forced_3d.yaml`)
are \(128^3\) with `temporal.grid: 5000`, so running them as shipped does not
reproduce a 30000-step, last-15000-steps average. Provenance: Frontier runs of
2026-08-19 via
`simulations/homogeneous_isotropic_turbulence/scripts/hit_forced_statistics.py`;
the raw JSON/npz were not kept in the repository (see
[LBM forcing open gaps](lbm_forcing_open_gaps.md)), so the
\(Re_\lambda\), \(k_{\max}\eta\) values are corroborated by the shipped-case
records and the remaining columns are provisional planning inputs -- regenerate
them with the script (at 30000 steps) before relying on them:

| run               | \(Re_\lambda\) | \(\lambda\) | \(\eta\) | \(k_{\max}\eta\) | peak compensated \(C_K\) | slope over \(n\in[2,6]\) |
| ----------------- | --------------- | ----------- | -------- | ----------------- | ------------------------ | ------------------------ |
| linear, Guo       | 34.2            | 9.14        | 0.795    | 2.50              | 0.107                    | -0.99                    |
| linear, EDM       | 37.4            | 9.19        | 0.765    | 2.40              | 0.111                    | -0.96                    |
| random modes, Guo | 57.1            | 13.04       | 0.878    | 2.76              | 0.133                    | -2.00                    |

Kolmogorov scaling would mean a compensated plateau near \(C_K\approx1.5\) and a
sustained \(-5/3\) slope. These peak at 0.11-0.13 with no plateau, and with the
spectral peak at mode 4 and the dealiased cutoff near mode 21 there is no decade
of separation to sustain one.

## The scaling that decides the campaign

With the physics' \(\nu = u_0 L/Re\) and a stationary integral scale
\(\ell \approx 0.166 L\), the box length cancels out of the Taylor-scale
Reynolds number:

\[
Re_\lambda = u'^2\sqrt{15/(\nu\varepsilon)},\qquad \varepsilon = u'^3/\ell
\;\Longrightarrow\; Re_\lambda \propto Re^{1/2},
\]

independent of \(N\). The grid buys resolution only. Predictions from the
measured point (the model reproduces \(128^3\), \(Re=1000\) as
\(Re_\lambda=37.9\), \(\eta=0.69\) against measured 34.2 and 0.795):

| \(N\)     | \(Re_\lambda\) at \(Re=5000\) | \(Re_\lambda\) at \(Re=16000\) | \(k_{\max}\eta\) at \(Re=16000\) | memory, 3 populations, float64 |
| --------- | ------------------------------ | ------------------------------- | --------------------------------- | ------------------------------ |
| \(128^3\) | 85                             | 170                             | 0.26                              | 1.3 GB                         |
| \(256^3\) | 85 (\(k_{\max}\eta=1.30\))    | 170                             | 0.52                              | 10 GB                          |
| \(512^3\) | 85                             | 152                             | 1.02                              | 81 GB                          |
| \(768^3\) | 85                             | 152                             | 1.57                              | 273 GB                         |

So the shipped cases are not under-resolved, they are under-Reynolds:
\(Re \approx 16000\) is what \(Re_\lambda \approx 150\) costs, and the grid then
follows from wanting \(k_{\max}\eta \gtrsim 1\).

## Phases

**Phase 0, go/no-go (~4 node-hours).** \(256^3\), \(Re=5000\): \(Re_\lambda
\approx 85\), \(k_{\max}\eta \approx 1.30\), \(\ell/\eta \approx 102\). Fits one
GCD; 20 eddy turnovers is 25500 steps, roughly 3.3 h. Random-mode forcing.
Answers whether plain BGK survives \(k_{\max}\eta \approx 1.3\) at this Reynolds
number and whether a partial \(-5/3\) window appears. If BGK destabilizes, the
campaign changes shape rather than scale: the entropic path is the only stable
alternative and it costs ~100x per step, so the answer would be a cheaper
stabilizer, not a bigger grid.

**Phase 1, geometry (~2 node-hours).** Two guards bound the campaign:

- Distributed weak-fluid forcing requires `mesh_shape[0] == mesh_shape[1] == 1`,
  so only slab decompositions are available. `[1, 1, 8]` is legal today, which is
  enough for one node; lifting the restriction needs the distributed parity run
  under [LBM forcing open gaps](lbm_forcing_open_gaps.md).
- The solenoidal projection is rejected under decomposition, which rules the
  **linear** law out of any decomposed run -- unprojected it amplifies acoustic
  modes exponentially, and 50000 steps would expose that. Random-mode forcing is
  divergence-free by construction and its two-rank parity is already tested, so
  the campaign should use it and distributed projection stays optional.

**Phase 2, the production run (20-45 node-hours).** \(512^3\), \(Re=16000\),
random-mode forcing, slab decomposition `[1, 1, 8]` on one node: ~48000 steps,
roughly 20 h. That exceeds the 2 h batch cap, so either the `extended` partition
(<= 24 h) in one shot or two jobs with checkpoint/restart — forced resume uses
the half-force contract: `ForcingLaw.applied_half_force` is checkpointed
(`ForcingLaw.checkpoint_state` in
[law.py](https://github.com/khegazy/neurde/blob/main/neurde/forcing/law.py)), and
`prepare_forced_forward`
([forcing/step.py](https://github.com/khegazy/neurde/blob/main/neurde/solver/lbm/forcing/step.py))
raises on a forced resume whose law does not carry it (called from
`LBMSolver.begin_rollout` in [solver.py](https://github.com/khegazy/neurde/blob/main/neurde/solver/lbm/solver.py)). If Phase 0 finds \(k_{\max}\eta \approx 1\) too marginal,
\(768^3\) instead: ~44 h across two extended jobs.

**Phase 3, the two pieces of missing code.**

- **IO.** \(512^3\) D3Q27 float64 is 29 GB of populations _per step_, and even
  the observables are 4.3 GB per step, so dumping fields is not an option. The
  campaign must compute diagnostics in memory the way
  `simulations/homogeneous_isotropic_turbulence/scripts/hit_forced_statistics.py` does -- but that script has no
  checkpoint/restart, which a 20 h run needs. Either add restart to it, or drive
  `neurde.apps.simulate` with a large `io.save_every_n` and a handful of
  snapshots, and compute HIT scales afterwards with the experiment statistics
  script or a future parametric diagnostic port (see
  [LBM forcing open gaps](lbm_forcing_open_gaps.md)); forecast diagnostics
  today only expose the vortex / compressible registry names, not the full HIT
  scale set.
- **A stationarity and spectrum gate.** Nothing currently asserts anything about
  the measured statistics. Criteria worth encoding: a compensated plateau within
  ~20% of \(C_K \approx 1.5\) over at least half a decade, cumulative forcing
  work balancing \(\varepsilon\) to a few percent, and a dilatational fraction
  below \(10^{-2}\).

**Phase 4, recalibration.** The random-mode `variance` was tuned at \(128^3\),
\(Re=1000\) and does not transfer -- the stationary velocity scales as
`variance^(1/3)` through \(\varepsilon \sim \langle|a|^2\rangle T_{\rm corr}\).
A short calibration run precedes the long one, and the result is a new case
YAML, hence a new identity key, so no existing dataset is disturbed.

**Total: roughly 30-50 node-hours, three or four submissions, one new case.**

<!-- prettier-ignore-end -->
