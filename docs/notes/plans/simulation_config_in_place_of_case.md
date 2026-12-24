---
kind: plan
area: config
status: open
opened: 2026-12-23
---

# Replace the `case` slot with simulations

**Status:** all three steps built.

## Goal

A run config has no `case` block. It describes the simulations that it computes or learns from: one for
`simulate`, one for each entry of `data` for training. No entry is special.

`simulation` is the word because the files live in `simulations/`, the `simulate` app runs them, and a
dataset records the simulation that made it.

## What a builder takes

A solver is built from a `SolverRunConfig`, which holds one simulation. That interface stays. The problem
is the run that holds several: it keeps the first in the `case` slot and the others beside it.

## Steps

1. **The run holds the other simulations as typed configs. Built.** `NeurdeRunConfig.other_simulations`
   replaces the raw `case_config` block of each `MixtureMember`. Closure and solver training build each
   model from a whole simulation.
2. **Move the blocks to the root. Built.** `physics`, `lattice`, `discretization` and the rest sit at the root
   of a simulation file and of the composed config. The `case.` prefix rewriting and the merge of `case.io`
   are gone. Compose still marks a run without a simulation file with `no_case_file`.
3. **Rename what is left. Built.** `CaseConfig` becomes `SimulationConfig`, and the run's field is
   `simulation`. The app takes `sim=<group>/<id>`, as do campaign specs. The `case` key of a dataset's
   `config.yaml` becomes `simulation`, and `scripts/rename_case_in_records.py` rewrites existing datasets and
   run directories. The code does not read both keys. Internal names such as `case_id`, `case_physics` and
   `CaseObstacles` keep the old word.

Dataset identity keys digest the values and not the word `case`, so no step changed them.

## Open points

- The typed run holds `simulation`, that of the first entry, and `other_simulations`. One list would drop
  the special first entry. `SolverRunConfig.simulation` is what a builder reads, so the list needs a second
  type for the run.
- `MixtureMember` still carries `physics_config` and `lattice_config`, which the data loader reads. A
  dataset of a surrogate can list members by hand to train on several jump lengths.
- `compose_mixture` composes the whole run once for each further dataset. Step 2 can compose the
  simulation alone.
- `group` and `id` name the outputs of a run. A run on several datasets takes them from the first.
- A change this wide conflicts with work on other branches. `collisions_reorganization` is the base of this
  one. `learned-closure-cell-local` is not merged.
