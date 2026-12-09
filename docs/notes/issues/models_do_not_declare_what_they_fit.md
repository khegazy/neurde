---
kind: issue
area: models
status: open
opened: 2026-10-15
---

# Models do not declare which lattices, dimensions and physics they fit

**Status:** open (2026-10-15).

## What is checked today

- Compose: a closure model's population label must be one the case's physics advects (`derived_field_keys` raises
  "the model learns closures for [...], which the ... physics does not advect"); KBC accepts only the stability models it can use
  (`NUMERIC_STABILITY_TAKEN`, `NeurdeRunConfig` validator).
- Load: a checkpoint carries its `interface` (the resolved model config plus lattice, less the settings that leave the function
  alone) and every load compares it, naming the differing leaf (`model.method_config.activation: checkpoint 'relu', this run
'tanh'`) and the component (`'G'` is refused as `'F'`). `neurde/checkpoints/interface.py`.

## What is not

- A model file states no supported lattices, spatial dimensions or physics, so `model=<name>` on a case it does not fit fails when
  the net is built or loaded (a state-dict size mismatch for another lattice or an extra input), not at compose with a reason.
- The interface stores the config as resolved at build time, so a width of `-1` (the concatenated input channel count) stays `-1`
  and the checkpoint does not record the width it was built with.
- `input_observables: all` must be resolved before construction.

## Proposal

Each model declares (a) the physics types, (b) the lattices or `D` and `Q` it fits and (c) the conditioning scalars it reads
(`conditions`, now derived from its `input_observables`), and compose checks them against the case with a message naming the
model and the mismatch. Store the resolved widths in the interface. This is the compose-side half of
[cross_physics_models.md](../plans/cross_physics_models.md); a model that spans physics states a union of physics rather than one.
