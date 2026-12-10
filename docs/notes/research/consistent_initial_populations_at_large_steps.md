---
kind: research
area: finite_volume
status: measured
opened: 2026-11-30
---

# The equilibrium start at a step longer than the relaxation time

A run that starts on `F = Feq` loses amplitude in its first steps, and the loss stays for the whole
run. The loss grows with `dt / tau`. This note holds what was measured to find the source, to
choose a seed, and to build the consistent initialization. It was `initialization_policy: mei2006` and is now the only start
([the decision](../decisions/initial_populations_have_no_policy.md)). The method and its limits are in
[the consistent initialization](https://github.com/khegazy/neurde/blob/main/docs/utils/normalization.qmd).

## The loss and its source

The case is `testing/finite_volume_weakly_compressible_2d`: a Taylor-Green shear wave on a 32 by 32 periodic
box, D2Q9, `tau = 0.554`, `mp5`. The exact amplitude is `exp(-2 nu k^2 t)`. The table
holds the amplitude at `t = 60` over the exact one, in the solver.

| CFL | dt / tau | `Feq` start | consistent start | ideal start (map) |
| --- | -------- | ----------- | ---------------- | ----------------- |
| 1   | 1.8      | 0.99798     | 0.99652          | 0.99661           |
| 2   | 3.6      | 0.97859     | 0.99610          | 0.99665           |
| 2.5 | 4.5      | 0.96409     | 0.99570          | 0.99674           |
| 3   | 5.4      | 0.94644     | 0.99515          | 0.99693           |

The ideal start is the slow eigenvector of the collide-and-stream map of one Fourier mode. The 0.34 %
that it falls short by is the lattice's own rate error, the same at every step.

- The decay rate between two times is `nu k^2` to 0.4 % at every CFL from 0.5 to 3. Only the amplitude
  is offset.
- A 9 by 9 map of one mode reproduces the solver to 1e-4. One step is
  `diag(exp(-i q.c dt)) ((1 - b) I + b E)`, with `b = (dt / tau) / (1 + dt / 2 tau)` and `E` the
  linearised equilibrium. The stored population is the transformed `f~`, so the map is the lattice BGK
  map with `tau_LB = tau / dt + 1/2`. At CFL 1 the lattice Boltzmann solver has exactly this offset.
- An exact Fourier shift instead of `mp5` changes the amplitude by 1e-5. Sweeping `y` before `x`
  changes the fields by 1e-14. The transport and the axis order are not the source.

## Seeds on the map

The map, amplitude over exact at `t = 60`, `tau = 0.554`:

| CFL | `Feq`   | `Feq + f1` | `Feq + (1 + dt/2tau) f1` | frozen iteration | eigenvector |
| --- | ------- | ---------- | ------------------------ | ---------------- | ----------- |
| 2   | 0.97869 | 0.98501    | 0.99641                  | 0.99624          | 0.99665     |
| 3   | 0.94656 | 0.95975    | 0.99545                  | 0.99540          | 0.99693     |
| 5   | 0.84802 | 0.87328    | 0.98718                  | 0.99224          | 0.99978     |

`f1 = -tau (c . grad) Feq`. The plain Chapman-Enskog seed removes a quarter to a half of the loss. The
best coefficient on `f1` is `1.23, 1.46, 1.92, 2.85, 6.03` at `dt / tau = 0.45, 0.9, 1.8, 3.6, 9`, close
to `1 + dt / 2 tau`, because the stored non-equilibrium part is `(1 + dt / 2 tau)` times that of `f`.

At `tau = 0.006` and CFL 2 (`dt / tau = 333`) the amplitudes are 0.99034 (`Feq`), 0.99987
(`(1 + dt/2tau) f1`) and 1.00000 (frozen iteration with the moments restored, and the eigenvector). Without
the restore, 200 iterations leave 1.00088 at that `tau`.

The frozen iteration is the map `f -> S(f) - Feq(m(S(f))) + Feq(m0)`. Taking the equilibrium at the
macros of `S(f)` includes the time derivative of the macros without a closed form.

## How fast the iteration converges

Steps to reach a residual of 1e-5 of the first one, on the map of one shear mode:

| dt / tau | b     | Picard | depth 3 | depth 4 | depth 5 | depth 8 |
| -------- | ----- | ------ | ------- | ------- | ------- | ------- |
| 0.001    | 0.001 | > 400  | > 400   | 21      | 7       | 7       |
| 0.007    | 0.007 | > 400  | 289     | 17      | 7       | 7       |
| 0.067    | 0.065 | 149    | 56      | 12      | 7       | 7       |
| 0.33     | 0.29  | 35     | 11      | 8       | 7       | 7       |
| 1.8      | 0.95  | 5      | 4       | 4       | 4       | 4       |
| 16.7     | 1.79  | 48     | 7       | 6       | 6       | 6       |
| 167      | 1.98  | 351    | 7       | 7       | 7       | 7       |
| 2000     | 2.00  | 180    | 9       | 8       | 7       | 7       |

The plain iteration contracts at `1 - b`. A viscous flow has `b` near 0 and a stiff one has `b` near 2.
Each node shifts a mode by its own phase, so several eigenvalues lie near one in the viscous case, and
the mixer needs one difference for each. A depth of 5 covers six decades. In the solver the runs took 4
to 9 steps (shear wave, CFL 1 to 3), 6 (lattice Boltzmann) and 4 to 13 (gas).

## The acoustic mode

On the map, with the seeds sharing the macros of the slow acoustic eigenvector, the largest deviation of
the density from the eigenvector over 200 steps (`tau = 0.554`):

| CFL | `Feq`  | frozen iteration | `j_x / (c_s rho)` of the eigenvector |
| --- | ------ | ---------------- | ------------------------------------ |
| 0.5 | 5.8e-3 | 5.3e-4           | 1.0032                               |
| 1   | 1.3e-3 | 1.6e-4           | 1.0007                               |
| 2   | 1.6e-2 | 2.9e-3           | 0.9910                               |
| 3   | 4.5e-2 | 1.1e-2           | 0.9744                               |

- The iteration cuts the error by 5 to 25 times for CFL up to 2, and by 4 times at CFL 3. The remainder
  is of order `k c_s dt`: the iteration holds the macros fixed, and the acoustic mode moves them by
  `exp(-i omega dt)` in a step.
- The macros of the slow acoustic eigenvector differ from `j = c_s rho`: 0.9910 at CFL 2. The scheme has
  a time error in the macros of a wave. No seed of the populations changes that.

## In the solver

**Lattice Boltzmann**, `testing/minimal_weakly` (entropic BGK, 48 by 48, CFL 1, 300 steps), amplitude over
exact: Re 100 (`tau_LB = 0.583`) 0.99679 and 0.99955, Re 1000 (0.508) 0.99635 and 0.99919, Re 20000
(0.5004) 0.99521 and 0.99914, for the equilibrium and the consistent start. The seed takes 6 steps and
0.02 s.

## Forcing, refinement, decomposed domain, memory and random fields

Measured on 2026-11-30. The seed steps each iterate as the first step of a run (`after_seed` and `prepare_initial_state`,
then the step). A forcing law and the sources of the physics are in the iteration. A refinement is not. The forcing table
below compares the two choices for the law. The first version of the seed left the law out.

**Forcing law.** The shear wave of the weakly compressible case with a linear law (rate 0.01), amplitude over the exact
$\exp((\text{rate} - 2\nu k^2)t)$ at $t = 12, 48, 96$. The `law-in` row keeps the law in the iteration.

| CFL | Start       | $t = 12$ | $t = 48$ | $t = 96$ |
| --- | ----------- | -------- | -------- | -------- |
| 2   | equilibrium | 0.97851  | 0.97307  | 0.96506  |
| 2   | law off     | 0.99564  | 0.99013  | 0.98199  |
| 2   | law in      | 0.99854  | 0.99302  | 0.98486  |
| 1   | equilibrium | 0.99926  | 0.99948  | 0.99872  |
| 1   | law off     | 0.99782  | 0.99804  | 0.99728  |
| 1   | law in      | 0.99756  | 0.99778  | 0.99702  |

- The table above was measured before the offset fix. With it, the `mei2006` rows at CFL 2 are 0.99581, 0.99030 and 0.98216
  at $t = 12, 48, 96$, and at CFL 1 they are 0.99782, 0.99803 and 0.99727. The `law in` rows overshot the ideal 0.9966 by the
  offset that the first step added again. The unforced seed reaches the ideal, so the fixed rows are the correct ones.
- Keeping the law moves the amplitude by +0.29 % at CFL 2 and -0.03 % at CFL 1. The drift over time is the same
  in both rows, 1.4 % over the run at CFL 2. The forcing scheme causes it, not the start.
- At CFL 1 the equilibrium start is nearer one than either consistent start: 0.99926 against 0.99782 and 0.99756.
  The unforced equilibrium start is 0.99798 there, so the forcing adds 0.13 % to it. The cause was not isolated.
- Leaving the law out failed on the lattice solver. A first sweep of the cases (37 of 131, before it was stopped) showed that all 20 acoustic cases
  with a source stopped at `a forced step needs the solver's forcing_term, and this solver has none`. The lattice solver also
  writes the half step of its sources into the populations after the seed. An iteration that does not do the same has the
  wrong fixed point by that half step. Each iterate now goes through what the start of a run does. `acoustic/mvp-source`
  converges in 21 steps and takes 0.7 s.
- The lattice solver with a linear law (rate 0.01, Re 100): the forced amplitude over the unforced one times the growth factor
  is 0.99808 with `mei2006` and 0.99810 with the equilibrium start at 20 steps. At rate 0.03 it is 0.99344 and 0.99351. The seed
  does not change the forced response. A rate of 0.03 gives NaN at 180 steps with both starts.

**The default.** The consistent start is the only start now (a case with an analytic corrector keeps it). A copy of the
tree with it as the default failed 188 tests of the wide suite. The triage found four defects of the seed and fixed all of
them. The first two were found before the option went.

- The first step of the finite-volume solver moved the seeded populations by half a source again. That was 52 tests. A quiescent box
  under a constant force gained $a t$ 6 % high at $\tau \ll \Delta t$ and 6 % low at $\tau \gg \Delta t$. It is exact now.

- A force that turns with the velocity was reported off by the second order of its half step. The rotating shallow-water plane
  kept its speed $6 \times 10^{-4}$ off the painted one on the lattice solver and $3 \times 10^{-5}$ to $5 \times 10^{-5}$ off
  on the finite-volume one, for the whole run, where the equilibrium start kept it to round-off. The lattice image now takes
  the passes of the half step on the settled state, and the finite-volume method reads the macros with the shift that the step
  staged at the start. Both are round-off now.
- The finite-volume rollout did not apply the tracks of runtime control before the seed, so a law that a track drives was
  read at its configured rate. A law configured at 50 and driven to 1.0 gave another run than one configured at 1.0.
- A step observer and the probes of the run saw the steps of the iteration (11 face-corrector lines for 2 steps).

The 117 failures that remained were tests that assume an equilibrium start. They are now explicit about it (`settle=False`,
`equilibrium=True` of `initial_fields`, `equilibrium_start=True` of the rollout helpers), or they changed what they expect:

- an oracle that starts from the equilibrium: the vectorial lattice Boltzmann step of the MHD paper, and the comparisons of
  one step operator between a plane and a box (MHD, 8 tests);
- a property of the equilibrium: the stated variance of the seeded lattice (32 acoustic tests, which read the second moment
  of the seeded populations), the flux as the first moment of the populations, a uniform state, the energy of a stressed box
  that the test builds by hand;
- a start that the test counts or records: a hook of the boundary, a forward hook of a module, the face-corrector log, where the
  steps of the iteration took part;
- bit-exactness across a density gauge, a unit system or a scale of the tube: an iteration that stops at a tolerance is not
  bit-exact. A new test holds the gauges to $10^{-5}$;
- a refined box whose coarse level and patch take the populations of a uniform fine reference: they took its non-equilibrium
  part, which belongs to the step of the fine level;
- a state that the test builds on a grid other than the solver's (6 shallow-water tests, the `INDICES element is out of DATA
bounds` error): no step can read it, so the iteration cannot start. The equilibrium start never stepped it;
- the first step of a forced run, where the equilibrium start loses $c_s^2 k^2 / 3$ of the force to the streaming (1.3 %) and
  the consistent start does not. The test expects the full gain.

Two limits came out of it.

- A blast between two walls at a pressure ratio of 1e5 does not settle, and the populations cannot take its macros. The method
  refuses the iterate, and the run starts from the equilibrium with a warning, so its mass and energy are exact.
- The initial patch of the finite-volume gas with a jump of eight in density is 1.3 % under the coarse range in the fixed gauge,
  where each population is interpolated by itself and the non-equilibrium part is large. It holds after every step of a refined
  run too, and it did not before only because the first patch was on the equilibrium.

**Sources that do not settle.** `write_sources` finds the half step of a source that reads the populations it is written
into by repeated passes. It stopped at 64 passes unless the change reached the epsilon of the dtype.

- `compressible_mhd/random_turbulence`: on iterate 7 the passes ended in a limit cycle of $10^{-12}$ of the source in float64,
  2.9e-12 and 9.2e-13 alternating. That is thousands of times the epsilon and far below the discretization error. The
  function now counts a change below the square root of the epsilon, at the end of the passes, as settled. A start that
  settled before takes the same path.
- `compressible_mhd/orszag_tang_vortex`: on iterate 3 the passes are a true two-cycle of $10^{-4}$ (6.7e-5 and 1.3e-4). The
  strain of the Powell source reaches one on an iterate with a non-equilibrium part. The seed now logs a warning and the run
  starts on the equilibrium. Without the write inside the iteration this case converged in 7 steps, so the fallback gives up
  something that the first version had. The other lattice MHD cases that were run seed with the write.

**Shock tubes and slow cases.** Sod, 100 cells, 60 steps, mean density error over the exact Riemann solution (the table of
`tests/solver/finite_volume/test_fixed_gauge_gas.py`):

| Transport | $\mu$ | Equilibrium | `mei2006` | Steps  |
| --------- | ----- | ----------- | --------- | ------ |
| face flux | 1e-5  | 6.125e-3    | 6.124e-3  | 7      |
| SL        | 1e-5  | 7.136e-3    | 7.125e-3  | 9      |
| face flux | 1e-3  | 1.232e-2    | 1.236e-2  | 60 cap |
| SL        | 1e-3  | 1.234e-2    | 1.239e-2  | 60 cap |

- The two starts agree to within 1.5 % of the error in every row, with and without the cap. A shock tube neither gains nor
  loses.
- Residual of the last iterate against the first, for the cases that hit the cap: `compressible_mhd/blast_wave` 5000 times
  lower, `ryu_jones_2a` 390, `torrilhon_tube` 3000, `random_turbulence` 5500, `double_rarefaction/default` 18 and `toro_2` 73. None
  of them grew. The minimum was at the last iterate in all six. These cases converge slowly. They do not diverge.
- A run pays one solver step for each iteration. The `orszag_tang_sl` seed took 8.1 s for 5 iterations because one step of
  that case is 1.6 s on this CPU. Neither start compiled a graph in that run, so the cost is not a compile.

**Decomposed domain.** The lattice solver of `testing/minimal_weakly` on two gloo ranks of a 2 by 1 mesh
(`tests/distributed/consistent_seed_selftest.py`), with a random velocity of wavenumbers up to 4 on the 32 by 32 grid.
The seed on each brick equals the brick of the seed on the whole grid to $10^{-10}$. Both ranks take 16 steps, as the
whole grid does. Without the sum over ranks in the mixer the bricks differ from the whole grid. Without the maximum over ranks
in the residual the ranks stop at different steps and wait on each other. The test then times out.
The run used the CPU of the desktop. It does not cover a GPU or more than two ranks.

**Memory.** The peak of the iteration, as growth of the resident set over the carrier, in states of the populations
(lattice solver, CPU, 1024 by 1024, full history): 20.7, 24.7 and 28.7 states at depths 1, 3 and 5. One step of the
solver adds 6 states. The seed takes the depth that the free memory allows
(`anderson_depth`, 80 % of the free memory), from 5 down to 1. Ranks take the smallest depth.
A run whose free memory is below 21 states of the populations still fails the seed.

**Random fields.** The lattice solver, `testing/minimal_weakly`, 32 by 32, a random velocity of 50 % of the largest
value, the converged seed as the reference (depth 12, up to 4000 steps).

| Field               | $Re$  | Steps to converge | `mei2006` at 60 steps | Equilibrium start |
| ------------------- | ----- | ----------------- | --------------------- | ----------------- |
| wavenumbers up to 2 | 20000 | 9                 | $1 \times 10^{-6}$    | 0.06              |
| wavenumbers up to 4 | 20000 | 16                | $7 \times 10^{-7}$    | 0.10              |
| wavenumbers up to 8 | 20000 | 319               | $4 \times 10^{-3}$    | 0.32              |
| wavenumbers up to 4 | 1000  | 15                | $1 \times 10^{-6}$    | 0.09              |
| wavenumbers up to 8 | 1000  | 103               | $2 \times 10^{-4}$    | 0.31              |
| white noise, 5 %    | 20000 | 1167              | 0.08                  | 0.90              |
| white noise, 50 %   | 20000 | 2554              | 0.14                  | 0.72              |
| white noise, 50 %   | 100   | 34                | $3 \times 10^{-6}$    | 0.36              |

: The velocity error against the converged start, as a fraction of the amplitude of the random part. The columns of the
two starts give the largest value over 1, 4, 16 and 64 steps. The 60-step column uses a seed that stopped at its cap. {#tbl-random}

- A field that the grid resolves converges in about 10 to 20 steps. The slow part is the modes near the grid scale, where the
  map is nearly singular as $\tau \to \tfrac12$. Two depths (5 and 12) give the same error at 60 steps.
- A depth of 12 does not speed up white noise: the cost is the number of near-singular modes, not the depth.
- At 60 steps the velocity error is at least 5 times below that of the equilibrium start in every row, and far below it where the
  field is resolved.

## Not tested

- The shear mode of a weakly compressible D2Q9 fluid, one `tau` for the map, and one-dimensional gas
  waves. No entropy mode, no nonlinear flow, no three-dimensional case, no wall.
- A step above one cell for the gas. The build refuses it (a realizability limiter).
- More than two ranks, a GPU, and a decomposed domain with a refinement or a forcing law. The fallback of a start whose
  sources do not settle is a decision of one rank. If a halo exchange sits in the write on another rank, the ranks could
  disagree.
- Whether the step that the seed compiles is the step that the run uses under `launch.compile`.
- A refinement of the lattice solver. Its hierarchy passes populations between the levels and does not rescale their
  non-equilibrium part (the volumetric method of [@Rohde2006]). The patch start holds 1.82 times the non-equilibrium part
  of the uniform fine grid. The Dupuis–Chopard factor $\tau_f / (r \tau_c)$ predicts 1.82 for BGK
  ($\tau$ of 0.556 and 0.611, ratio 2, Reynolds number 100). The table gives the error of the velocity at the coarse
  cells against the uniform fine grid, as the norm of the difference over the norm of the reference. The start named in the first
  column is the start of both levels and of the reference.

  | Start       | Step | Composite | Coarse level alone |
  | ----------- | ---- | --------- | ------------------ |
  | Equilibrium | 1    | 7.3e-3    | 1.05e-2            |
  | Equilibrium | 5    | 4.4e-3    | 6.6e-3             |
  | Equilibrium | 40   | 2.8e-3    | 4.8e-3             |
  | Consistent  | 1    | 5.5e-4    | 1.07e-4            |
  | Consistent  | 5    | 9.7e-4    | 3.25e-4            |
  | Consistent  | 40   | 1.16e-3   | 7.1e-4             |

  The consistent start is 2.4 times better than the equilibrium start with the refinement at step 40. The refinement is now
  1.6 times worse than the coarse level alone, where it was better with the equilibrium start. A rescale of the non-equilibrium
  part by the BGK factors does not remove this. At the patch start it brings the ratio to 1.00 and halves the error at steps 1
  and 5 (2.6e-4 and 5.7e-4). At step 40 it leaves 1.06e-3. A scalar rescale of the ghost fill (0.2 to 0.7 of the
  populations that the collision leaves) and of the populations that return to the coarse level (0.8 to 1.8) made the error at
  step 40 larger in every case, 1.8e-3 to 7.4e-3. The unscaled exchange was the best of those that were tried. The interface
  error is therefore not the non-equilibrium mismatch. A transfer of the physical stress, which would need no
  collision-specific factor, has the same limit. It was not built.

- A refinement with a source, and a gas whose heat flux relaxes at its own time (`match_step` moves one factor for each population).
- The lattice solver with a refinement and a forcing law together. The run config refuses that pair.
- Memory on a GPU, and a three-dimensional grid.

## Literature

Cited ones are in the bibliography. The others come from search results and are not verified.

- Mei, Luo, Lallemand and d'Humieres 2006 (`MeiLuoLallemandDHumieres2006`): the iteration with the
  velocity held, which this work follows. The paper reports that the error of an equilibrium start
  persists, and prefers the iteration to a Chapman-Enskog seed because the discrete derivatives differ from
  the continuous ones.
- Caiazzo, _Analysis of lattice Boltzmann initialization routines_: the same iteration as an algorithm,
  and an accelerated version with another relaxation time. Not verified.
- dugksFoam initialises the transformed population with the equilibrium, which is the start measured here.
  Not verified.
