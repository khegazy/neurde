---
kind: plan
area: io
status: deferred
opened: 2026-07-20
---

# Observable-only lattice bootstrap (`F ≈ Feq` regeneration)

**Status:** deferred design note. Recording can already omit lattice
populations via `io.record_populations=false`; there is **no** train-time
policy yet that rebuilds `F` / `G` (or collided fields) from observables.

## TL;DR

`io.record_equilibria=false` (the default) + the dataset's own reconstruction
rebuild **equilibria** (`Feq` / `Geq`) from observablescopic fields. That path is sound
because `Feq = Feq(ρ, u, T, …)` is a closed function of observables.

Omitting **non-equilibrium** populations (`F`, `G`, …) is a different problem.
A naive bootstrap `F(0) = Feq(observables(0))` (and likewise for `G`) is sometimes
used for cold starts, but it throws away the non-equilibrium content that
solver / stability training usually needs. Do not wire that as a silent
default “reconstruction” parallel to `reconstruct_equilibria`.

## What exists today

| Knob                    | Default | Effect                                                                                                                                                                                            |
| ----------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `io.record_equilibria`  | `false` | Drop `*eq` keys under `mesoscopic/dists/` at write time                                                                                                                                           |
| `io.record_populations` | `true`  | Keep non-eq lattice pops (`F`, `G`, `F_collided`, …)                                                                                                                                              |
| (automatic)             |         | A `*eq` label the file lacks, and the case has an analytic `simulate_equilibrium_closure` for, is rebuilt from the observables wherever the sample is consumed (train, eval, forecast, snapshots) |

Defaults: `IOConfig.record_equilibria` and `IOConfig.record_populations`
([io.py](https://github.com/khegazy/neurde/blob/main/neurde/config/components/io.py)); the labels a training dataloader asks
for are `DatasetTrainConfig.input_dists` and `target_dists`
([training.py](https://github.com/khegazy/neurde/blob/main/neurde/config/components/training.py)).

With `record_populations=false`, rollouts can still keep observables (and
optionally equilibria). Loading a solver dataset that asks for `input_dists: [F]`
fails with an explicit `KeyError` pointing at this issue
(`NeurdeDataset._missing_dist_message` in
[datasets.py](https://github.com/khegazy/neurde/blob/main/neurde/data/rollout/dataset.py)) — by
design until a bootstrap policy is chosen.

**The initial-condition half is already done, at the solver, not the dataset.**
`KineticSolver.seed_populations_from_observables`
([kinetic_solver.py](https://github.com/khegazy/neurde/blob/main/neurde/solver/base/kinetic_solver.py)) builds the
initial populations from observablescopic observables alone: `F = Feq` for each
advected label, plus a non-equilibrium part: the analytic one that the case initializer's
registered population corrector supplies, or else the iterated step of the solver, see
[consistent_initial_populations_at_large_steps.md](../research/consistent_initial_populations_at_large_steps.md)).
What does not exist is the dataset-side equivalent: substituting populations for
a recorded rollout whose populations were dropped.

## Why a regeneration policy is iffy

1. **Information loss.** Non-eq content is not a function of observables alone.
   Setting `F = Feq(ρ, u, T)` is an ansatz, not a reconstruction of the
   recorded kinetic state.
2. **Training semantics.** Solver / learned closure / stability objectives that
   supervise or condition on `F`/`G` would train against equilibrium
   populations, not the gathered dynamics, unless the experiment is
   explicitly observable-only / eq-initialized.
3. **Collided / intermediate fields.** Keys like `F_collided` have no unique
   observable map; a bootstrap would need a documented per-key policy or to refuse
   those labels.
4. **Asymmetry with equilibria.** Equilibrium reconstruction is exact (given
   the physics’s `Feq` operator). Population bootstrap is approximate and
   experiment-specific.

## Future work (when we come back)

- Decide which workflows are in scope beyond the solver's own IC seeding: full
  rollout substitution, learned-closure-only, etc.
- If implemented, prefer an **explicit** train flag (e.g.
  `bootstrap_distributions: feq_from_observables`) rather than overloading
  the equilibrium reconstruction, which is automatic.
- Document which `target_dists` / `input_dists` labels are allowed under that
  flag, and fail loudly for unsupported keys (`*_collided`, raw `F` when the
  policy is IC-only, …).
- Add fixture tests that prove the bootstrap matches a deliberate
  `F = Feq(observables)` reference — not bit-equality to a full-population
  rollout.

## Related code

- Write filter: `ResultRecorder._mesoscopic_for_recording`
  (`neurde/io/gather/recorder.py`)
- Eq rebuild: `EquilibriumReconstructor`
  (`neurde/data/rollout/equilibrium_reconstruction.py`)
- Missing-pop errors: `NeurdeDataset._missing_dist_message`
  (`neurde/data/rollout/dataset.py`)
- IC seeding: `KineticSolver.seed_populations_from_observables`
  (`neurde/solver/base/trial.py`)
