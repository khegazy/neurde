---
kind: issue
area: config
status: open
opened: 2026-10-15
---

# Unverified after the config restructure

**Status:** open (2026-10-15). Things the restructure changed or implies that nobody who owns them has confirmed.

## Behaviour changes to confirm with the owners

- **MHD closure target.** Targets are derived from the model and the task: an MHD `train_learned_closure` target went from `Feq` to
  `Gmageq` in the gate diff. Not run.
- **The DEQ width campaign.** `campaigns/scaling/dp_stability_deq.yaml` now uses `models/stability_deq_mlp.yaml` (a model with
  `layer_widths`). Composes; not run, and its owner has not confirmed the model.
- **Targets of the cases that were never trained** (`lodi`, `control_*`, `li`, `ibm`): `[Feq, Geq]` became `[Geq]` and
  `[F, G]` became `[Geq]` for `ibm/cylinder_*`; training on them is not meaningful, but the change is a behaviour change.
- **`train_stability` on TGV and Kolmogorov** has no target now and `train_solver` gains `mse` on `stability_scale`: a solver run
  with a learned stability model scores the recorded scale on every case whose `simulate_stability` is not `none` (Alex chose this).

## Things that stopped working

Documented in [config.qmd](../../config/index.qmd) (`resolved_config.yaml` and resume; `weights.<component>=`) and
[campaigns.qmd](../../campaigns/index.qmd) (seed-matched weights).

## Physics statements for the group to confirm

These were made while designing the models and were not checked by a physicist: the state variables each physics should show a
model, that isothermal is the compressible physics at fixed T, which dimensionless numbers (tau, Ma, Re) a stabilizer should be
conditioned on (tau - 1/2 = Ma N / (c_s Re) at fixed Ma, so Re alone does not set relaxation across grids), and whether
vorticity MSE needs a length scale in its weight.

## Known failures that predate this work

`python -m neurde.apps.check case=testing/minimal task=train_solver check_yes=true` exits 1;
`tests/solver/lbm/stability/learned/test_native_deq.py` is flaky under `-n`.
