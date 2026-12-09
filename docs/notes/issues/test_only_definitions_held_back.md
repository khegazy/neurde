---
kind: issue
area: tooling
status: open
opened: 2026-10-11
---

# Definitions only tests read, held back from the sweep

**Status:** open. The sweeps for code in `neurde/` that only tests use removed or moved more than 40 of them; these
stay, each for a reason that needs a decision from whoever owns the feature. The sweep script (a scan of the
definitions of `neurde/` for names that appear only under `tests/`, plus a scan of module constants) is not in the
repository; to regenerate the list, check each candidate with `git grep -nw <name> -- neurde scripts configs` and
count a hit only if it is not the definition itself. Several are a feature that was written and
never wired, which is a defect to fix rather than code to delete.

## Written, never wired

- `BaseEquilibrium.seed_warm_start`: the setter of a warm start whose getter
  (`warm_start(region)`) the inlet reads; nothing in production seeds one, so an initial
  condition cannot hand the equilibrium its multipliers.
- `launch.save_model` (`LaunchConfig` in `neurde/config/components/launch.py`, documented in `docs/config/index.qmd`):
  copied onto the train context (`neurde/runtime/train_context.py`, always `True`) and the eval context
  (`neurde/evaluation/eval_context.py`, always `False`) and read by nothing, so it does not decide whether a model is saved.

## Documented API or a set kept whole

- `LinkFrame.has_whole_links`, `Kinetics.by_label`, `PopulationLatticeMap.is_single`: methods of a
  public class that the API snapshot pins. Production reads their siblings.
- `Variants.unregister`: documented and run in `docs/api/config.qmd`.
- `Layer.relaxing` and the other analytic references under `neurde/reference/`.
- `FacePassFluxResult.pc`: the `StepObserver` hook contract, which `scripts/finite_volume_probes/face_pc.py` reads.

## Not test-only (the scan cannot see how they are found)

Registry and plugin classes (`MultipoleSourcesLaw`, `UniformEnergyForcing`, the learned closure and
stability networks, the surrogate solvers, the calculators found by `inspect.getmembers`),
abstract-method implementations (`FlatCaseConfigSource.load_config`), and metric methods
resolved by name.
