---
kind: plan
area: training
status: open
opened: 2026-10-15
---

# Solver training on a mixture of cases

**Status:** open (2026-10-15). `data=[a,b]` trains closures (`train_learned_closure`) and stability models (`train_stability`) on
several cases; `train_solver` refuses it (`_data_is_a_mixture_this_task_can_train_on` in `neurde/config/run_models.py`).
Mixture mechanics: [docs/config/index.qmd](../../config/index.qmd), "Pretraining on several cases".

## Why a solver run cannot just take the same list

- **The relaxation time belongs to the solver's context.** tau is computed at each collision from
  `context.solver_physics_parameters()` (`neurde/physics/common/bgk.py`), whose viscosity is the case's
  (`nu = U N / Re`, so tau - 1/2 = Ma N / (c_s Re) at fixed Ma). One run builds one solver with one context, so a
  mixture would roll every sample out with the first case's tau.
- **The model's context is one case's.** The learned parts read the parameters of the context they were built with live; a
  sample of another case reads the first case's (this is the bug the dataset `conditions` fixed for pretraining).
- **A rollout has no sample to read conditions from.** `relaxation_time_F` is a mesoscopic field on the carrier during a rollout, but
  the feature builder looks in `fields.observables` and then the context's parameters (`InputSpec.build_features` in
  `neurde/solver/base/input_spec.py`), so a `relaxation_time_F` input would raise in a solver run (not re-run).
- **Batches must still be one grid, one unit system.** The samplers and the collate check already enforce this; a solver
  step also needs the grid, boundaries and obstacles of the case.

## Options

1. One solver per case in the run, sharing the learned submodules (closure and stability weights are Q- and
   case-independent in shape for the closure; the stability net is Q-bound when it reads a population). The trainer takes the
   solver of the batch's case. DDP wraps the shared weights.
2. tau per sample, with one solver: only for cases that share everything but tau, and the solver would have to
   take tau as a field instead of a constant.

Option 1 is the general one. Either way the stage order is closure, stability, then solver, so this waits for a stabilizer
that learns ([stability_model_does_not_beat_a_constant.md](../issues/stability_model_does_not_beat_a_constant.md)).

## To check when built

- Resuming a mixed run (nothing has tried it; the resolved config records `data` and `mixture`).
- Conditioning in a rollout (`relaxation_time_F` and physics parameters from the solver's own case).
- Mixed batches across ranks ([mixture_limits.md](mixture_limits.md)).
