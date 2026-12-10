---
kind: plan
area: units
status: open
opened: 2026-09-03
---

# Two different things are called "characteristic scales"

**Status:** open, design + feature. Requested by the repository owner: the
scales that _define a flow_ must be recorded with a dataset, and must not be
confused with the scales used for _normalization_.

## The collision

The word "characteristic" names two unrelated things:

| Name                                                               | Meaning                                                                                                                | Lives in                                                                                                                                                                                | On disk?                                                                                   |
| ------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| `characteristic_scales`                                            | **normalization**: the four divisors `{mass, length, time, temperature}` that convert physical values to lattice units | `CharacteristicScalesConfig` ([`neurde/config/common/units.py`](https://github.com/khegazy/neurde/blob/main/neurde/config/common/units.py)), the run's `characteristic_scales`          | **yes** — JSON file-level attr (`run_attributes` in `neurde/io/rollout/run_attributes.py`) |
| `char_length`, `char_velocity`, `char_density`, `char_temperature` | **flow definition**: `L0_p`, `U0_p`, `rho0_p`, `T_ref_p`, the physical scales that say what problem is being solved    | each physics' authored `parameters.reference` block (`BaseReferenceSpec`, [`neurde/config/physics/base.py`](https://github.com/khegazy/neurde/blob/main/neurde/config/physics/base.py)) | only inside the `config.yaml` written beside the file; no rollout attribute                |

The `char_*` names are the fields of `FlowReference` in
[`neurde/units/flow_reference.py`](https://github.com/khegazy/neurde/blob/main/neurde/units/flow_reference.py), which the grid
derivation reads from `reference.{length,velocity,temperature,density,height}`.
The reference block is physics-specific: `CompressibleReferenceSpec` carries
`density`, `temperature`, `length`, `velocity`; `MhdReferenceSpec` only
`density`; `ShallowWaterReferenceSpec` only `height`. Many case YAMLs
under `simulations/` author a `reference:` block.

The two are genuinely different quantities that happen to share a word, and
they are not interchangeable:

- **Normalization scales are a units choice.** Length and time are pinned to the
  discretization; density and temperature are partly free gauge. Changing them
  must leave the physics identical — that invariance is asserted by
  `tests/normalization/test_unit_invariance.py`.
- **Flow scales are physics.** `U0`, `L0`, `nu` are what make the run _this_
  problem rather than another one. Change `U0` and the Reynolds number changes;
  the answer is supposed to be different.

A reader who sees `characteristic_scales` in a recorded file gets the units
bookkeeping, not the flow definition, and nothing in the name says so.

## What is missing

**The flow-defining scales have no attribute of their own.** They are authored
in `physics.parameters.reference` and consumed by the optimal-grid derivation
(and by physics that read `reference.density` as the physical reference). The rollout
writer records, as file-level attributes
(`run_attributes` in [`neurde/io/rollout/run_attributes.py`](https://github.com/khegazy/neurde/blob/main/neurde/io/rollout/run_attributes.py);
names in [`neurde/io/rollout/attrs.py`](https://github.com/khegazy/neurde/blob/main/neurde/io/rollout/attrs.py)):

- `characteristic_scales` (`CHARACTERISTIC_SCALES_ATTR`);
- the `normalization_plan` report (`NORMALIZATION_PLAN_ATTR`, the serialized
  `ScaleReport`), whose `physical` block holds the reference scales the case states
  (the density, temperature, length and velocity of the physics' reference state, in the
  case's units), and whose `similarity` block the groups it states.

The save config is dumped beside the file as `config.yaml`
(the HDF5 writer in `neurde/io/rollout/backends/hdf5/writer.py`; built by
`simulate_save_config` in `neurde/runtime/hydra/simulate_save_config.py`). It records the case whole
(`"case": to_plain_value(cfg.case)`), so the authored `physics.parameters.reference`
travels with the dataset there. That is a sidecar file, not part of the
self-describing rollout, and a case that authors no `reference:` (or only the
subset its physics allows) records nothing about `U0` or `L0`; its `physical` block has
no entry for them.

The similarity groups the case states (`reynolds`, `mach`, `prandtl`, `knudsen`,
`froude` in `SimilarityParameters`, `neurde/units/similarity.py`;
`BasePhysics.stated_similarity`) are in the plan's `similarity` block. Those are the
dimensionless _consequences_ of the flow scales, not the scales themselves — and they
are lossy: `Re = U0 L0 / nu` does not let you recover `U0`, `L0` or `nu`.

## What is wanted

1. **A separate, clearly named home on disk for the flow scales**, distinct from
   `characteristic_scales` and from the plan's `physical` block, which holds only the
   scales the reference state states. Suggested `flow_scales` (or `reference_flow`), with
   explicitly-suffixed members so the frame is never in doubt, in the style the
   repo settled on for `lat_ref_temperature` vs `t_ref_p`:

   ```
   flow_scales = {
       "velocity":     U0_p,     # physical
       "length":       L0_p,
       "time":         T0_p,     # = L0_p / U0_p unless authored
       "density":      rho0_p,
       "temperature":  T_ref_p,
       "kinematic_viscosity": nu_p,
   }
   ```

   `time` deserves care: a flow has both a convective time `L0/U0` and (for
   compressible or gravity-wave problems) an acoustic one `L0/c`. Whichever is
   stored should say which it is rather than being a bare `time`.

2. **Recorded to disk beside `characteristic_scales`**, as its own file-level
   attribute, so a dataset is self-describing: one attribute says how to convert
   units, the other says what problem was solved. Readers must tolerate its
   absence, as they already do for the pressure-offset attribute.

3. **Populated on every run.** The reference block is optional and physics-specific,
   so a case that states `reynolds` in `physics.parameters` and no
   `reference.velocity` / `reference.length` never names `U0` or `L0`; the flow
   scales would have to be either authored by the case or derived from what it
   does state. Deciding that is the design work — see the open questions.

4. **Not confused with the free gauge.** Density and temperature appear in both
   sets with different meanings: `characteristic_scales["density"]` is a gauge
   choice with no physical content, while `flow_scales["density"]` is a physical
   reference density. If both are recorded under similar names this will be
   misread, so the naming has to keep them apart.

## Open questions

1. **Where do flow scales come from when `reference:` is absent or partial?**
   Options: require them in the existing `reference:` block; derive what is
   derivable from existing keys (`velocity_init`, `reynolds`) and record `null`
   for the rest; or require them only where a physical unit system is declared.
   Recording partial information is probably better than recording none,
   provided the absent entries are explicit rather than defaulted to 1
   (`FlowReference.length_or_unit` in `neurde/units/flow_reference.py` defaults to `1.0`).
2. **Should the similarity groups be recorded alongside?** They are derived, so
   strictly redundant, but they are what a reader usually wants first, and
   storing both allows a consistency check on load.
3. **Does this interact with the config hash?** The `reference:` block is already
   authored and already part of the case. Recording it on disk adds no new hash
   input; adding new keys to it does.

## Related

- The `lat_ref_temperature` / `t_ref_p` disambiguation in `neurde/units/`, where
  the lattice constant and the macroscopic normalization anchor were both called
  a "reference temperature". The fix there was to name the frame in the
  identifier; the same discipline applies here.
