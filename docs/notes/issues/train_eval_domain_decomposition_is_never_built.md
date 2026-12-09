---
kind: issue
area: runtime
status: open
opened: 2026-10-01
---

# Train and eval never build a spatial domain decomposition

**Status:** open, documented only (2026-09-30, found while consolidating the config
that feeds `NeurdeContext`). Not fixed: the fix needs rank-local dataset slicing,
which is its own change.

## What the code does

Simulate and verification build a real
:class:`~neurde.runtime.distributed.layout.DomainDecomposition` from
`run_cfg.domain_decomposition` with `build_domain_decomposition(global_grid=…,
process_config=…, decomposition_config=…, periodic=…)` and pass it to `build_simulator`
(`build_run_simulator` in `neurde/simulation/run_from_config.py`).

Train and eval used to pass `to_plain_value(cfg.domain_decomposition)` — a plain
dict — to the model factory, whose argument handling replaced anything that was not a
`DomainDecomposition` with `DomainDecomposition.disabled()`. So
`domain_decomposition.enabled: true` has never sharded a train or eval run: every
rank builds the whole grid. Since the config consolidation, train and eval pass
nothing, and the factories use the disabled layout explicitly — the same behaviour,
without the type mismatch hiding it.

## What a fix needs

1. Build the layout in `run_training` (`neurde/runtime/train_context.py`) and
   `_build_model` (`neurde/evaluation/eval_context.py`) the way simulate does, on the
   model grid (`all_data["discretization"]["model"]`), with `periodic` from the
   case's boundary conditions.
2. Slice each batch to the rank's local block before the forward, and gather or
   reduce what the loss and metrics need across ranks.
3. Test with a two-rank run that the loss matches the single-rank loss.
