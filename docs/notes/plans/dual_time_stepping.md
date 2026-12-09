---
kind: plan
area: lbm
status: deferred
opened: 2026-11-10
---

# Dual-time stepping: a time step that is not the lattice step

**Status:** deferred, nothing built. The question is whether the temporal discretization
of the lattice-Boltzmann solver (and of the finite-volume solvers) can be separated
from the spatial one, as Ji & Luo (2026) do for the LBE. This note records what the paper
does, where the code would take it, what it needs, and where it would not help.

## What the paper does

Ji & Luo, _Dual-time stepping methods for the lattice Boltzmann equation_, Computers &
Fluids **313** (2026) 107055, on a cell-centered D2Q9 BGK lattice.

- One collide-stream pass at the lattice step `δt = δx / c` is a residual
  `A(f) = (f_streamed(f_collided) − f) / δt`. Streaming stays node to node, `ω = δt / τ` is
  unchanged and so is the viscosity relation.
- A physical step `dt = k δt` (the paper uses `k` = 25, 50, 100) is a multi-step time
  physics (BDF2) around inner pseudo-time iterations that drive `A` to zero.
  With `m` inner point iterations the cost is `m` lattice steps, so the point iteration
  alone gains nothing.
- The gain comes from a multigrid cycle as the inner solver (weighted Jacobi smoother on
  `A`, defect correction, piecewise-constant and bilinear transfers, the same `ω` on every
  level, `δt_H / δt_h ≤ 2`, cell-centered grids).
- Reported: the Taylor-Green error is 7.9–9.1e-6 in velocity against 6.7e-6 for the LBE
  (`dt` = 25 to 100 `δt`), at a speedup proportional to `dt` (1.25 to 5, each physical step
  costing about 20 lattice steps). Cylinder at Re = 100, `D = 20 δx`: 4.8x overall (1.58
  against 0.076 per step at `dt` = 100). Mean lift, the rms drag and the wake length differ
  from the LBE (the rms drag by about 30 %, the wake length by about 3 %).
- Reported limits: the double shear layer at `dt` = 100 departs from the LBE at
  `t / t_c ≈ 0.4`, enstrophy is 2 to 6 % off at `t_c`, and the vorticity shows spurious
  oscillations. The authors find the method inappropriate for flows with rapid temporal fluctuations,
  list aeroacoustics among the problems whose physics needs a small step anyway, and leave
  the choice of `dt` open (adaptive time stepping and mesh refinement are their next
  steps).

The method is Jameson's dual-time stepping for finite-volume codes (AIAA 91-1596, 1991)
applied to the distribution functions; Gsell, D'Ortona & Favier (Phys. Rev. E **101**, 023309, 2020) applied it to the hydrodynamic variables of the LBE only.

## What the code has

- **A trial seam.** `TrialSolver.step` (`neurde/solver/base/trial.py`) runs
  `begin_step`, then per trial `begin_trial`, collide, advect, `judge`, and `on_reject`
  when a trial is refused. The policy is `TimeSteppingPolicy`
  (`neurde/solver/base/protocols.py`). The LBM policy accepts every trial at a fixed `dt`;
  the finite-volume policy (`neurde/solver/finite_volume/timestepping/policy.py`) proposes a CFL step, judges the
  candidate and retries at half the CFL number.
- **A clock with a variable step.** `time` and `dt` are on `observables`, and the simulator
  adds `dt` after each accepted step, so a recorded, checkpointed step can be longer than one
  lattice step.
- **The other direction already exists.** `neurde/solver/lbm/stream/interpolation.py` shifts
  populations by a fraction of a cell (Lagrange or B-spline kernels), which gives a step
  shorter than the lattice step. Dual-time stepping gives a longer one.
- **The finite-volume solver has a free step.** `dt` is `cfl * min_d(spacing_d / max |v_d|)`, so no lattice ties
  it to `dx`.

## Fit

**LBM.** `collide` followed by `advect` (with the domain faces, post-stream hooks, obstacles
and forcing) is `A` in the paper's sense. Everything the step does besides `A` (the clock,
rollout statistics, runtime control, moving obstacles, component states) is what an inner
iteration must not repeat.

**Finite volume (DUGKS and semi-Lagrangian).** A finite-volume residual is the classical setting of
dual-time stepping. Both transports depend on `dt` inside the step (the DUGKS face flux
reconstructs at the half step; the semi-Lagrangian read takes departure points over `dt`),
so `A` is not `dt`-independent as it is for the lattice. The route is the paper's: a fixed
pseudo-step inside the inner iteration, a physical `dt` outside. Whether that is consistent
for the DUGKS flux is not checked.

**Surrogate.** A learned right-hand side would take a time physics directly (`F + dF` is
forward Euler); no other solver does.

## What it needs

1. **A residual without side effects.** `LBMSolver` exposes `A(fields)` (collide, stream,
   boundaries, forcing) that touches no clock, statistics, control or obstacle state. This is
   a refactor of `_single_step_*`, valuable on its own for tests.
2. **An advance hook.** The `TimeSteppingPolicy` hooks decide acceptance only; the trial loop
   always collides and advects once. A dual-time step replaces that body with inner
   iterations and judges on the residual norm, so the solver's step is what becomes
   replaceable, next to the policy.
3. **A grid hierarchy.** A context, a solver, obstacles and halos per level, plus restriction
   and prolongation and their treatment at walls and open faces (the paper reports divergence
   from improper boundary transfers). A model is built for one grid today.
4. **Time bookkeeping.** Inner iterations carry no physical time; one accepted step is one
   physical step of `k` lattice steps, with `time_index`, recording cadence, checkpoints and
   runtime control counted in accepted steps.
5. **Controls.** Cycle type, smoothing counts, inner cycles per step and the weight `λ` as
   a typed config block; none is a tuned constant of the code.

## Where it would not help

- **Compressible and thermal cases, shocks.** The paper tests incompressible isothermal
  BGK. A multigrid smoother on a hyperbolic problem with shocks is a separate question.
- **Acoustics and fast transients.** The paper finds fast transients a poor fit and lists
  aeroacoustics among the problems that need a small step; the acoustic and turbulence
  cases here do.
- **Fidelity.** The reported extra dissipation conflicts with the fp64 accuracy the data
  and the learned closures are compared at.
- **A GPU.** The lattice step is bandwidth-bound; whether coarse levels pay on a GPU is
  not known.
- **Learned closures.** A closure trained at the lattice step is evaluated inside `A` at the
  same step, so it is unaffected; backpropagating through inner iterations is a separate
  cost.

Where it would pay is slow or steady low-Mach flow at low Reynolds number (the cylinder
case, a transient to a steady state).

## A first test, before any of the above

Step the Taylor-Green case with BDF2 and point iterations of the existing step as `A`
(no multigrid), against the analytic solution, at `dt` = 25 and 50 lattice steps. It
checks that `A` can be separated, that the error trend of the paper's Table 1 is
reproduced, and what a physical step costs against a lattice step. Multigrid is built only
if that reproduces.

## Related

- [Interpolated streaming](interpolated_streaming.md) is the step shorter than the lattice
  step.
- [What the DUGKS solver does not share yet](dugks_solver_port.md).
