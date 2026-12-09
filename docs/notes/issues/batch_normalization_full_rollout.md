---
kind: issue
area: training
status: open
opened: 2026-09-11
---

# Batch normalization and full LBM rollouts do not compose

**Status: OPEN.** `normalization: batch` is an ML conditioning frame (per-step
mean/std, optional running stats in checkpoints). It is not the simulate
default and no tracked case YAML sets `normalization: batch`. A multi-step
compressible LBM rollout under it is not supported, and the conversion to the
case's units reads the batch switch (§3).

## 1. Mechanism

`Normalize.normalize` applies `feature_transform` to every partition in
`consumes` (`neurde/normalization/normalize.py`), and `DEFAULT_CONSUMES` in the
same file includes `dists`. `Simulator.step` (`neurde/simulation/simulator.py`)
brackets `solver.step` with `self.normalize(fields)` /
`self.denormalize(fields, applied)`, with `normalization_type=run_cfg.normalization` set
where the solver is built. The transform z-scores any floating tensor of
dimension >= 2 (`is_normalizable` in `neurde/normalization/feature.py`), with no
observable/distribution split. So under batch, `F` and `G` are z-scored every step.

The rollout entry is `solver.normalize(fields, feature=False)`
(`LbmRollout._run_obstacle` in `neurde/solver/lbm/rollout.py`): a units conversion only, unconditional,
before the observable-only IC seed. A seeded `F`/`G` is therefore built in lattice
units and z-scored by the first step's bracket.

Z-scoring populations breaks the moment identities (`Σ_q F_q ≠ ρ`) before
collide and observables projection. The per-step denormalize is intended (it reverses
the pre-step z-score); the failure is that the state entering physics is
already invalid. The mechanism and the likely fix (restrict the per-step
feature transform to observables) are carried by
[normalization.qmd](../../utils/normalization.qmd#batch-normalization).

## 2. Observed behavior

Case `sod/subsonic`, grid `16×4`, a few steps, `units: lattice`. Recorded when
the mechanism was diagnosed; not re-run against the current tree.

| Mode                     | Outcome                                                                                                                                                                      |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `normalization: lattice` | Completes; no nonfinite observables                                                                                                                                          |
| `normalization: batch`   | Aborts after step 1 with `solver_stopped:nonfinite_observables`; `temperature` / `pressure` nonfinite in ~36/64 cells; Levermore on `G` hits max iterations in ~56% of cells |

Sod is the harshest case tried (discontinuous left/right state gives large
spatial stds, Levermore on `G`, few cells per side of the jump), not a unique
one: any full LBM rollout under batch hits the same mechanism.

`test_batch_normalization_tolerates_an_observable_only_ic`
(`tests/solver/lbm/test_solver.py`) passes because it checks observable-only
seeding at `pred_length=1` only. No test covers multi-step batch with a
compressible physics.

## 3. The conversion to case units reads the batch switch

`normalization: lattice | batch` was split into compute units (the constant
`SOLVER_UNITS`, not a config key) and `normalization: none | batch`
(`NormalizationType` in `neurde/config/common/normalization.py`, held as
`Normalize.normalization_type`). Four readers still ask the batch question to decide
a units one:

| Site                                                                              | What it decides                                       |
| --------------------------------------------------------------------------------- | ----------------------------------------------------- |
| `BaseSolver.payload_for_file` in `neurde/solver/base/solver.py`                   | whether a recorded payload is converted to case units |
| `BaseSolver.merge_recording` in `neurde/solver/base/solver.py`                    | the same, for the merged results                      |
| `build_forcing_term` in `neurde/solver/lbm/forcing/build.py`                      | refuses a forcing term under `batch`                  |
| `solver_units_signature`, `_signatures_match` in `neurde/simulation/lifecycle.py` | saved vs current value compared on resume             |

A `normalization: batch` run therefore skips the conversion back to the case's units
although it computes in lattice units like any other run. A `normalization: batch`
config reaches the host through the solver build. With `sod/subsonic` under `SI` and a
density gauge of 2, one step reproduced §2 (`solver_stopped:nonfinite_observables`,
36/64 cells non-finite); that aborts before recording, so the missing conversion has
not been observed directly.

The fix is to key those sites on the units (whether the model computes in a system
other than the case's) and not on the switch, once batch can run physics at all (§4,
move 2).

## 4. Recommended moves

1. **Document** — batch is ML-oriented; simulate stays on lattice.
2. **Fix the bracket (if batch must run physics)** — restrict
   `feature_transform` in `Normalize.normalize` to observables (or an explicit
   allowlist) so the code matches the lattice-mode invariant. Deferred until a
   training workflow needs batch-normalized fields through a multi-step simulator
   forward; none in tracked configs.
3. **Hard guard** — refuse multi-step LBM rollouts under `normalization: batch` with
   full collide on populations / iterative equilibria, unless (2) lands.
4. **IC seam** — if (2) lands, decide whether the observable-only seed runs before
   or after the observables' feature transform.

Related: [normalization.qmd](../../utils/normalization.qmd#batch-normalization).
