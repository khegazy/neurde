---
kind: plan
area: finite_volume
status: partial
opened: 2026-10-27
---

# Collisionless vacuum in the finite-volume solver gases, and the multiscale methods that would carry it

**Status:** the relaxation cap is implemented as `solver.vacuum_density` (below); the multiscale
families are not. Nothing else here is implemented. This records what was measured on
`double_rarefaction/default`, why a relaxation-time cap is only a stopgap, and two multiscale
families to consider later. See also
[`solver.qmd`](../../finite-volume/solver.qmd) ("What the solver cannot do"; Leblanc's cold
side is the same regime).

## The problem

The compressible gas relaxes at $\tau = \mu / p$ with a constant $\mu$. Where $p \lesssim 10^{-7}$
(a rarefaction's vacuum, Leblanc's cold side) $\tau \to \infty$ and the gas is collisionless:
free-streaming beams, not an Euler gas. The finite-volume solver holds a cell's distribution on 4 nodes per axis,
re-projected each frame hop onto a Grad/Hermite expansion of order 3 (PRE 106, 015301), which
cannot hold counter-streaming beams. Two separate effects follow on `double_rarefaction/default`
($\mu = 10^{-3}$, $N = 800$, GPU, fp64, 0 rejects in every run below):

1. **Model offset.** The vacuum is wider than the exact Euler one (about 0.23 of the box,
   against 78 of 800 cells) and the density outside it is 2 to 5 % off. It does not shrink with
   $N$ (400 to 1600) and does shrink with $\mu$. It is the correct answer of the BGK model at this
   $\mu$, not an error of the physics.
2. **Cell-to-cell scatter and hot cells in $T$.** Neighbouring vacuum cells differ in $T$ by
   about 20 % (median) at every $N$ and $\mu$, and the peak grows (T max 24, 21, 138 for
   $N$ = 400, 800, 1600). The exact $T$ in the vacuum ($\approx 3\times10^{-4}$) is ill-defined
   anyway, since it is a ratio of tiny conserved quantities.

## Measurements

**Cap** (scratch monkeypatch of `relaxation_time`, not in the repo):
$\tau \leftarrow \min(\mu / p,\; K\,\Delta x / (|u| + \sqrt{\gamma T}))$.

|          | accepted steps | wall (s) | T max | T log-jump, cell to cell (median) | $\rho$ error outside vacuum | $p$ error outside vacuum |
| -------- | -------------- | -------- | ----- | --------------------------------- | --------------------------- | ------------------------ |
| no cap   | 10519          | 465      | 20.7  | 0.17                              | 2.1e-2                      | 3.0e-2                   |
| $K = 10$ | 1306           | 47       | 0.35  | 0.03                              | 1.1e-2                      | 1.6e-2                   |
| $K = 1$  | 1096           | 28       | 0.10  | 0.00                              | 5.1e-3                      | 5.9e-3                   |

Both effects go away, so the collisionless regime owns both. Caveat: at this $\mu$ and $N$ the
bulk already has $\tau c \approx \Delta x$, so the cap also lowers $\tau$ in the fan, and part of
the $\rho$ and $p$ gain is lower viscosity, not the vacuum.

**Cap only in near-vacuum cells** (same $K = 1$ cap, applied only where $\rho < \varepsilon\,\rho_{\mathrm{ref}}$,
$\rho_{\mathrm{ref}} = 1$ the initial density; scratch):

|                         | accepted steps | wall (s) | T max | T log-jump (median) | $\rho$ / $u$ / $p$ error outside the exact vacuum | cells with $\rho < 10^{-4}$ (no cap 186, exact 78) |
| ----------------------- | -------------- | -------- | ----- | ------------------- | ------------------------------------------------- | -------------------------------------------------- |
| no cap                  | 10519          | 465      | 20.7  | 0.17                | 2.1e-2 / – / 3.0e-2                               | 186                                                |
| $\varepsilon = 10^{-4}$ | 1104           | 31       | 0.16  | 0.01                | 2.0e-2 / 1.5e-2 / 2.9e-2                          | 164                                                |
| $\varepsilon = 10^{-6}$ | 2269           | 80       | 3.2   | 0.00                | 2.0e-2 / 4.3e-2 / 3.0e-2                          | 180                                                |

At $\varepsilon = 10^{-4}$ the scatter, the hot cells and the step cost go away (9.5 times fewer
steps) and the bulk error stays at the uncapped value, so the gain of the global cap on
$\rho$ and $p$ was its lower viscosity in the fan, not the vacuum. The vacuum itself is a flat
plateau at $T \approx 0.14$ (the exact value is ill-defined). The cost is a narrower vacuum
(164 against 186 cells, since the cut sits at the same $\rho$).

### Sweep (October 2026, GPU, fp64, one run at a time, $K = 1$, $\rho_{\mathrm{ref}} = 1$)

$\varepsilon$ on `double_rarefaction/default`, $N = 800$, $\mu = 10^{-3}$ (no cap: 10519 steps,
465 s, T max 20.7, scatter 0.19, 186 cells below $10^{-4}$, $\rho$ and $p$ errors outside the
exact vacuum 2.06e-2 and 3.01e-2):

| $\varepsilon$           | steps | wall (s) | T max | scatter | cells below $10^{-4}$ | $\rho$ / $p$ error |
| ----------------------- | ----- | -------- | ----- | ------- | --------------------- | ------------------ |
| $10^{-3}$               | 1096  | 29       | 0.15  | 0.00    | 156                   | 1.96e-2 / 2.92e-2  |
| $3\times10^{-4}$        | 1096  | 30       | 0.15  | 0.01    | 160                   | 1.95e-2 / 2.91e-2  |
| $10^{-4}$               | 1104  | 32       | 0.16  | 0.02    | 164                   | 1.96e-2 / 2.92e-2  |
| $3\times10^{-5}$        | 1145  | 35       | 0.45  | 0.01    | 170                   | 1.97e-2 / 2.93e-2  |
| $10^{-5}$               | 1316  | 41       | 0.82  | 0.01    | 176                   | 1.98e-2 / 2.94e-2  |
| $10^{-6}$ (earlier run) | 2269  | 80       | 3.2   | 0.00    | 180                   | 2.03e-2 / 2.97e-2  |

The window is $10^{-4}$ to $10^{-3}$: the step count is flat there and the vacuum narrows by up
to 16 %; below $3\times10^{-5}$ the step cost and T max come back.

$\varepsilon = 10^{-4}$ on the other cases, against the same case uncapped:

| case                        | steps (cap / none) | wall (s)    | scatter     | cells below $10^{-4}$ | $\rho$ / $p$ error (cap / none)                              |
| --------------------------- | ------------------ | ----------- | ----------- | --------------------- | ------------------------------------------------------------ |
| DR default, $N = 400$       | 554 / 3913         | 18 / 169    | 0.04 / 0.27 | 86 / 87               | 1.66e-2 / 1.64e-2 and 2.97e-2 / 3.02e-2                      |
| DR default, $N = 800$       | 1104 / 10519       | 32 / 465    | 0.02 / 0.19 | 164 / 186             | 1.96e-2 / 2.06e-2 and 2.92e-2 / 3.01e-2                      |
| DR default, $N = 1600$      | 2197 / 12503       | 63 / 551    | 0.00 / 0.17 | 336 / 376             | 2.24e-2 / 2.36e-2 and 2.90e-2 / 2.99e-2                      |
| DR default, $\mu = 10^{-5}$ | 1096 / 4164        | 35 / –      | 0.04 / 0.30 | 92 / 94               | 4.43e-3 / 4.51e-3 and 5.11e-3 / 5.24e-3                      |
| `toro_2`                    | 2093 / 2124        | 91 / 94     | –           | none forms            | 4.02e-2 / 4.00e-2 and 5.20e-2 / 5.21e-2                      |
| `leblanc/default`           | 22389 / 22674      | 1019 / 1032 | –           | none at the end       | 1.91e-2 / 1.87e-2 and 2.04e-2 / 2.03e-2                      |

- **Cost.** The capped step count is proportional to $N$ (554, 1104, 2197), the CFL scaling,
  where the uncapped one is not (3913, 10519, 12503).
- **Conservation.** The cap is a change of the collision's relaxation time, which conserves
  mass, momentum and energy. The capped run's totals differ from the uncapped one's by
  $10^{-14}$ relative on the double rarefaction and $10^{-13}$ on `toro_2` (an open box, same
  outflow); the capped fields differ from the uncapped ones by $10^{-3}$ (L1, relative) on
  $\rho$, $10^{-3}$ on $\rho u$ and $10^{-3}$ on the energy at $N = 800$, and by $10^{-4}$ at
  $\mu = 10^{-5}$.
- **Where it does nothing.** Without a vacuum (`toro_2`, Sedov) it changes nothing.
- **Leblanc was the one regression of the single-cell cap**, and the neighbourhood condition
  fixes it. No steps were saved, and the density error against the exact solution was 2 %
  worse (the maximum pressure error 4.3e-3 to 7.4e-3). A counter over the first 3000 steps
  showed the cap engaging in 42 single-cell instances, with $\rho$ down to $4\times10^{-7}$:
  undershoot at the foot of the expansion into the cold gas, not a vacuum. Sedov's
  bit-identical result means the GPU runs are deterministic, so the difference was the cap's.
  A tolerance on $\rho$ alone cannot tell undershoot from a vacuum; a vacuum is a region.

### Neighbourhood condition (cap only where the cell and both neighbours are below $\varepsilon$)

The cap applies where the maximum of $\rho$ over a 3-wide window per axis is below
$\varepsilon\,\rho_{\mathrm{ref}}$ (a 5-wide window is the same on Leblanc), $\varepsilon = 10^{-4}$, $K = 1$:

| case                        | steps (cap / none) | wall (s)    | scatter     | cells below $10^{-4}$ | $\rho$ / $p$ error (cap / none)          | cap engagements (cell-calls) |
| --------------------------- | ------------------ | ----------- | ----------- | --------------------- | ---------------------------------------- | ---------------------------- |
| DR default, $N = 400$       | 596 / 3913         | 20 / 169    | 0.04 / 0.27 | 86 / 87               | 1.65e-2 / 1.64e-2 and 2.98e-2 / 3.02e-2  | 44541                        |
| DR default, $N = 800$       | 1140 / 10519       | 34 / 465    | 0.02 / 0.19 | 168 / 186             | 1.96e-2 / 2.06e-2 and 2.92e-2 / 3.01e-2  | 180535                       |
| DR default, $N = 1600$      | 2243 / 12503       | 66 / 551    | 0.01 / 0.17 | 336 / 376             | 2.23e-2 / 2.36e-2 and 2.90e-2 / 2.99e-2  | 740394                       |
| DR default, $\mu = 10^{-5}$ | 1096 / 4164        | 38 / –      | 0.04 / 0.30 | 92 / 94               | 4.43e-3 / 4.51e-3 and 5.11e-3 / 5.24e-3  | 106490                       |
| `toro_2`                    | 2124 / 2124        | 92 / 94     | –           | none forms            | identical to uncapped                    | 0                            |
| `leblanc/default`           | 22674 / 22674      | 1005 / 1032 | –           | none at the end       | identical to uncapped (1.87e-2, 2.03e-2) | 0                            |

The double-rarefaction gain is kept (step counts 1 to 8 % above the single-cell cap's), and
Leblanc never engages the cap over its 22674 steps, so its result is the uncapped one to the
digit (the lowest density seen is $1.3\times10^{-7}$, in no run of 3 cells). Sedov was not rerun:
it never had a cell below $\varepsilon$, so the cap cannot engage there.

The vacuum is 1 to 12 % narrower in cells below $10^{-4}$ at $\varepsilon = 10^{-4}$ (16 % at
$10^{-3}$), the same density cut as the cap.

### Implemented: `solver.vacuum_density` (October 2026)

`FiniteVolumeCollision.tau` (cells and face strips) caps $\tau$ at $K\,\min(\Delta x) / \max_i |v_i|$ in the
`Vacuum.region` of `solver.vacuum_density` $\varepsilon$, with $K$ =
`VACUUM_RELAXATION_CROSSINGS` = 1 and $\max_i |v_i|$ the fastest node over every component of the
gauge (the speed `FiniteVolumeTimeStepping.compute_dt` takes, where the scratch runs above used
$|u| + \sqrt{\gamma T}$, about half of it; the two agree to a few per cent in the results). The
region is the $3^D$ box, by `max_pool{1,2,3}d`. It ships on `double_rarefaction/default`
($\varepsilon = 10^{-4}$, the only identity key that moves) and is off elsewhere. The measurements
of the implementation, GPU, fp64:

| run                                                             | steps (cap / none)       | wall (s) | notes                                                             |
| --------------------------------------------------------------- | ------------------------ | -------- | ----------------------------------------------------------------- |
| DR default $N = 800$                                            | 1145 / 10519             | 34 / 465 | $\rho$, $p$ errors 1.96e-2, 2.92e-2 (2.06e-2, 3.01e-2)            |
| DR strong (p 0.01, $u = \pm 4$), 1-D, $N = 256$                 | 673 / 14271              | 18 / 620 | T max 0.114 / 4693; $\rho$ error outside the vacuum 0.172 / 0.179 |
| the same along $x$ in 2-D, $256 \times 8$                       | 673 / not done in 25 min | 36 / –   | steps equal the 1-D run's                                         |
| the same along $y$ in 2-D, $8 \times 256$                       | 673 / not run            | 36 / –   |                                                                   |
| the same in 3-D (D3Q64, $64 \times 6 \times 6$)                 | 192 / 189                | 27 / 30  | the cap engages ($\rho_{\min}$ 5.5e-12 / 6.3e-13)                 |
| oblique double rarefaction in 2-D, $128^2$ (default and strong) | identical to uncapped    | 65 / 65  | no cell reaches $\varepsilon$: $\rho_{\min} = 2\times10^{-3}$     |

- **Axes.** The capped 2-D runs along $x$ and along $y$ agree to $10^{-9}$ in $\rho$ and $T$
  (the axis-exchange test of `test_collision.py` pins the same on a random state), and their step
  count is the 1-D run's. A 1-D and a 2-D field differ by $5\times10^{-3}$ (L1, relative), the
  structure the open $y$ faces of the strip put in, $4\times10^{-3}$ of the density across its 8 rows.
- **Uncapped, the axis-aligned runs are not reproducible across a transposition**: the 1-D
  strong run reaches T max 4693, and a $64 \times 4$ pair (along $x$ and along $y$, 300 steps)
  differs by 3 % in $\rho$ where $\rho > 10^{-3}$ uncapped and $2\times10^{-4}$ capped
  ($\varepsilon = 10^{-2}$ there).
- **The oblique vacuum does not form.** At $128^2$ a double rarefaction along the diagonal fills
  to $\rho \approx 2\times10^{-3}$ at the centre, with or without the cap, where the same problem along an
  axis reaches $10^{-56}$: a vacuum in a rotated frame is not held by the face-flux step
  (cause not investigated). The setting is a no-op there, not a test of it.
- **Grids** have one spacing (`DiscretizationConfig` refuses a non-uniform one), so the
  `min(spacing)` is the spacing and there is no anisotropic case.
- **Not done:** a decomposed (multi-rank) run, where a cell at the edge of a rank sees only its
  local neighbours; a case with an obstacle or wall beside the vacuum; $K \ne 1$.
- **Conserved totals.** The capped and uncapped runs differ by $10^{-14}$ where the waves have
  not reached an open face; in the strong run (the fronts at the faces) the totals differ by
  $8\times10^{-4}$ of the mass, through what the open faces let out of boxes whose fields differ by
  $10^{-2}$ in the bulk.

Not covered: other $\mu$ above $10^{-3}$, another $K$ (only 1 was run), and
a case where the vacuum meets a wall or an obstacle.

**More velocity nodes** (D2Q49, 7 per axis, same run, no cap): 4167 steps, vacuum T median 0.11
(6.3 on D2Q16), but T max 379, scatter median 0.28 and $\rho_{\min}$ 2e-11. Resolution of the
velocity set moves the offset and not the scatter, so the scatter is not only a velocity-set
effect (its mechanism is open).

**Hottest-cell trace** (D2Q16, no cap): the hottest cell heats about 10 % per step for 80 steps
while it empties (about $-4$ % $\rho$ per step); what arrives carries less specific energy than
the cell holds, so it is selective draining of a free-streaming cell, not injected energy. The
reframe's energy mismatch is $10^{-16}$ relative and the mass mismatch is exactly 0, so the
reframe is not the source.

## Why the cap is a stopgap, not a derivation

A grid-based Knudsen number ($\tau \le \Delta x / c$) is not a closure-validity criterion; that
depends on gradient length. Guo, Wang & Xu (PRE 91, 033313), the DUGKS paper, keeps $\tau$
physical and runs both limits, and has no vacuum case and no cap. The cap relaxes to equilibrium
where the closure cannot hold the physics, a modelling choice with no precedent in the
literature read so far. A criterion based on continuum breakdown (a gradient-length parameter,
as in hybrid DSMC-NS coupling) is the candidate to ground it, and has not been read.

A velocity-dependent relaxation time (the paper's own suggestion for rarefied supersonic flow) is
not a fix: it acts on distribution content beyond the Grad moments, which the closure discards at
every frame hop, and the vacuum stays collisionless however the collision term is modelled.

## Multiscale families to consider

### 1. Wave-particle (UGKWP), Liu, Zhu & Xu, JCP 401 (2020) 108977

Per cell and step the gas splits by $\mathrm{d}t / \tau$: a collisionless fraction
$e^{-\mathrm{d}t/\tau}$ is sampled as Monte Carlo particles that free-stream exactly in continuous
velocity until they collide, and the collisional remainder is a Maxwellian "wave" with an
analytic flux. Conservation is by finite volume of the conserved variables; $\tau \to \infty$
gives the collisionless Boltzmann solution and $\tau \to 0$ a gas-kinetic NS physics with no
particles. The cell and step are not limited by the mean free path.

- **For us:** carries the collisionless fraction without a closure or a cap; designed for
  hypersonic flow (the paper's cylinder at Mach 20 and 30, Kn 1 and $10^{-4}$, is the re-entry
  regime; 5.6 and 21.8 times faster than the deterministic UGKS on the two cylinder cases of its
  Table 2, 2.0 h to 21.5 min and 13.1 h to 36.1 min).
- **Not fixed by it:** the offset. It solves BGK, so the wide vacuum at $\mu = 10^{-3}$ is
  reproduced as correct. Particle noise replaces the scatter, and a cell below one particle's
  weight has no temperature (the paper uses 300 particles per cell and has no vacuum test; its
  robustness section only clips negative statistical densities in the flux).
- **Cost:** at $N = 800$, $\mu = 10^{-3}$, $\mathrm{d}t/\tau \approx 0.5$ across the fan, so a large
  share of the gas is particles; the efficiency claim holds at the two extremes.
- **Engineering:** variable particle count, particle halo exchange under domain
  decomposition, particle checkpoints, a stochastic rollout (identity keys, the regression
  tests and `torch.compile` structure assume determinism). A new solver family, not a
  closure. A deterministic variant (a finer velocity grid for the collisionless fraction, only
  where it is non-negligible) is an idea of ours, unchecked against the micro-macro literature.

### 2. Micro-macro KFVS for ES-BGK, Rossmanith & Sar, arXiv:2509.21832

The distribution is written as the equilibrium (macro, evolved as a fluid with kinetic
flux-vector splitting) plus everything else (micro, discretized on a velocity mesh, upwind), after
Bennoune, Lemou & Mieussens (JCP 2008). The macro closure takes its heat flux from the micro
part; the collision operator is handled by L-stable implicit steps in both, which makes it
asymptotic preserving; ES-BGK gives the right Prandtl number. Only the non-equilibrium part
needs the velocity mesh, which can be smaller and coarser than a direct kinetic method's.

- **For us:** deterministic, no particle noise, and a macro part that is a KFVS fluid solver,
  close to what the unbridged-face flux already is. It is the cheaper path to "model the
  micro part instead of capping $\tau$".
- **Not covered by the paper** (read: introduction, scope, conclusion, and a search of the text):
  no vacuum, no hypersonic case, no positivity discussion; tests are a shock tube, a heat
  transfer problem, a cylindrical Sod tube and a lid-driven cavity. Boundary conditions are
  stated to be harder than in a direct kinetic method; only diffuse reflecting walls are shown.
  Second order is future work, and the code is C++/MPI, not torch.
- **Same limit as above:** a collisionless vacuum is micro content, so the micro mesh has to hold
  the beams; the gain is that this is only needed where the non-equilibrium is large.

## Open questions

- Fraction of each shelf case that is collisionless: $\mathrm{d}t/\tau$ per cell across the
  cases (a particle-free measurement; not run).
- Which breakdown parameter would define the cap if it is kept, and whether it can be derived
  from the Hermite content the closure discards at a frame hop.
- Whether option 2's micro mesh can reuse the finite-volume lattice nodes (D2Q49-like) rather than add a
  separate velocity grid.
- The scatter's mechanism: D2Q49 did not remove it.

## Scripts

Scratch only (`$TMPDIR`, pruned): `dr_noise.sh`, `dr_noise_n.sh`, `dr_noise_analyze.py`,
`dr_taucap.py`, `dr_trace.py`, `dr_trace_analyze.py`, `dr_q49.sh`, run with
`scripts/finite_volume_probes/run_case.py`.
