---
kind: plan
area: surrogate
status: partial
opened: 2026-11-26
---

# The step of a surrogate: a per-sample time interval

**Status:** built, except the parts under "Not built". It follows the surrogate formulation
(`neurde/solver/surrogate/network.py`: `output: direct | residual`, the window, the
representation).

## Problem

A surrogate step is a jump between two recorded frames. The interval of that jump is a
fact of the data, and the surrogate does not know it.

- A finite-volume run takes a CFL step, so `time` is a running sum of steps that differ. Frames
  recorded every `io.save_every_n` accepted steps are therefore unequally spaced in time.
- An LBM run thinned by `io.save_every_n` or `io.save_burst` has equal or bursty spacing
  (`recorded_steps` of the dataset: 1, 3, 6, ...).
- Foundation models that we compare with (Poseidon, Walrus) take the lead time as an
  input. They need the interval on the carrier.

What a surrogate has today is `dt`, one Python float of the run. Training on a finite-volume
rollout is refused in three places. This was probed with the FNO on `sod/default` and
`isentropic_vortex/fast`.

1. The dataset asks for the population `F`, which a finite-volume rollout does not record.
2. The dataset reports `dt=None` for the data, and the model's time axis asks for a fixed
   `dt`.
3. A 1-D mesh on the D2Q16 velocity set of the case is refused for a streaming lattice, and
   the surrogate builds shift indices from integer links that the set does not have.

Stage 1 below fixes all three.

## What was built

The design changed in one point during the work. The carrier does not hold a per-step
interval that something writes before each rollout. The dataset gives each sample the
clock of every frame of its horizon, two tables `horizon_time` and `horizon_index`
(`neurde.fields.constants.HORIZON_KEYS`), and a surrogate step looks up its interval at the
`time_index` of its state. The tables never change during a rollout, so a chained block
(consecutive training), a chunked block (spaced targets) and a micro-batch all see the
right interval with no write-back. A state past the last frame repeats the last interval.

| Where                                     | What it does                                                                          |
| ----------------------------------------- | ------------------------------------------------------------------------------------- |
| `NeurdeDataset._horizon_clock`            | the tables of a sample, from `recorded_times` and `recorded_steps`                    |
| `NetworkSurrogate.horizon_step`           | the time and the solver steps from the state to the next frame                        |
| `NetworkSurrogate.courant`                | `step_dt * c / dx`, `c` the reference speed of the velocity set                       |
| `output: tendency`                        | the correction is the network output times the Courant number                         |
| `time_conditioning: channel`              | the Courant number as one more constant input channel                                 |
| `time_step`                               | replaces the tables with one step                                                     |
| `steps_to_targets` (`neurde/data/sample`) | the model steps to each target, in frames when the tables exist; plan, chunk and eval |
| `write_predictions_onto`                  | a surrogate with no population gets the time axis on its recorded clocks              |

Found on the way, all fixed at the root.

- `AccumulationPlan.split` read a frame as a solver step. A rollout thinned by
  `io.save_every_n` took the spaced path and failed with an `IndexError`.
- A surrogate with no population (`dists: []`) kept its live clocks on the forecast, so
  the clocks of a multi-step rollout had no time axis. The consecutive and the spaced
  training paths failed for every macroscopic surrogate.
- The loss compared the recorded clock `(B,)` with the target clock `(B, 1, 1)` by
  broadcasting. With a batch of 2 or more, one step never passed when the samples sat at
  different steps.

## Not built

- **`follow_data` in a forecast.** Eval samples carry the tables, so a validation rollout
  follows the data. A forecast from an initial condition with no data has no tables. It
  takes `dt`, or `time_step`.
- **The `cfl` mode,** a surrogate that chooses its own step from the predicted state.
- **The Poseidon and Walrus wrappers.** They read the Courant number from `courant`.
- **A window on unequal frames.** `extrapolation_order` assumes equal spacing.
