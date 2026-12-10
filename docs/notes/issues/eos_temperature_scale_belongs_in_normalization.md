---
kind: issue
area: units
status: open
opened: 2026-10-01
---

# Pin EOS temperature scale in Normalization, not `build_context` / physics

**Status:** open (physics/units refactor).

## Problem

Characteristic scales `{mass, length, time, temperature}` are assembled in
[`neurde/context/build.py`](https://github.com/khegazy/neurde/blob/main/neurde/context/build.py) (stage 2) before any
physics instance exists. After the default `temperature` gauge is chosen, context
build calls a classmethod on the physics' **`PhysicsParameters`**
(`build_context` in [`neurde/context/build.py`](https://github.com/khegazy/neurde/blob/main/neurde/context/build.py)):

```python
pinned = physics_cls.PhysicsParameters.eos_temperature_scale(
    completed_parameters,
    length=scales["length"],
    time=scales["time"],
    units=units,
)
if pinned is not None:
    ...  # raises under lattice/none when pinned != 1
    scales["temperature"] = pinned
```

Under `units: lattice` and `units: none` every scale is 1 by convention, so
`build_context` also raises `ValueError` when the pinned scale is not 1 (a case
that resolves a gas constant other than 1, for example `R_specific: 0.5`); only
a physical unit system, whose temperature scale absorbs the gas constant, can run
such a case.

Only `CompressibleFluidsPhysicsParameters` in
[`neurde/physics/compressible_fluids/parameters.py`](https://github.com/khegazy/neurde/blob/main/neurde/physics/compressible_fluids/parameters.py)
overrides `BasePhysicsParameters.eos_temperature_scale` in
[`neurde/physics/base/physics_parameters.py`](https://github.com/khegazy/neurde/blob/main/neurde/physics/base/physics_parameters.py)
(`T_scale = length² / (R_phys time²)` so `R_l = 1`). The hook exists so
EOS-nonlinear physics can pin temperature **without** a live physics, but it
pulls **units / lattice bookkeeping** onto the physics API surface.

The hook is also reached at physics construction: `BasePhysics.__init__` calls it
with `length=1.0, time=1.0, units=Units("lattice", {}, None)` and stores whether it returned
a scale as `physics.pins_lattice_temperature`
(`BasePhysics.__init__` in [`neurde/physics/base/physics.py`](https://github.com/khegazy/neurde/blob/main/neurde/physics/base/physics.py)).
The simulator guard that rejects `units: lattice` configs that would leave a non-unit
temperature scale when the EOS pins it reads that flag, not the hook
(`Simulator._check_lattice_unit_system` in
[`neurde/simulation/simulator.py`](https://github.com/khegazy/neurde/blob/main/neurde/simulation/simulator.py)).

## The two implementations of one relation

[`neurde/units/anchoring.py`](https://github.com/khegazy/neurde/blob/main/neurde/units/anchoring.py) holds
`anchor_temperature`, `C_T = T_ref / lat_ref_temperature` with
`C_u² = R T_ref / lat_ref_temperature`. Its docstring calls it the source of the
relation and `eos_temperature_scale` "the same relation solved for the
temperature scale". The two are not wired together:

- `anchor_temperature` is called only by the compressible grid optimizer
  (`CompressibleGridOptimizer.optimize` in
  [`neurde/physics/compressible_fluids/optimize_grid.py`](https://github.com/khegazy/neurde/blob/main/neurde/physics/compressible_fluids/optimize_grid.py)).
- `eos_temperature_scale` recomputes `length**2 / (R_phys * time**2)` on its own
  (`CompressibleFluidsPhysicsParameters.eos_temperature_scale` in
  [`neurde/physics/compressible_fluids/parameters.py`](https://github.com/khegazy/neurde/blob/main/neurde/physics/compressible_fluids/parameters.py)).
- `test_anchor_temperature_matches_the_equation_of_state_temperature_scale` in
  [`tests/units/test_anchoring.py`](https://github.com/khegazy/neurde/blob/main/tests/units/test_anchoring.py)
  checks the algebraic identity `dx² / (R dt²) == C_T` on `anchor_temperature`'s
  output. It never calls the hook, so nothing fails if the two drift apart.

The intended refactor, in which `eos_temperature_scale` delegates to
`anchor_temperature`, has not been done. The hook's own number is tested by
`test_the_equation_of_state_pins_the_temperature_scale_to_the_gas_constant` in
[`tests/physics/compressible_fluids/test_compressible_fluids.py`](https://github.com/khegazy/neurde/blob/main/tests/physics/compressible_fluids/test_compressible_fluids.py).

## Why this is the wrong layer

- **Normalization** ([`neurde/normalization/normalize.py`](https://github.com/khegazy/neurde/blob/main/neurde/normalization/normalize.py),
  [`docs/utils/normalization.qmd`](../../utils/normalization.qmd)) is where models
  declare compute units and where characteristic scales are consumed for
  convert / denormalize. Pinning `C_T` from `(dx, dt, R_phys, lat_ref_T)` is
  the same kind of decision as choosing `C_x`, `C_t` from the grid — not
  collide/stream physics.
- **Physics** should declare _what_ quantities mean (parameters, `quantities()`,
  `variables()`), not assemble the four global divisors at context-build time.
- **`build_context`** should stay “grid + parameters + identity →
  `NeurdeContext`”, without physics-type-specific scale algebra.

## Desired direction

1. Move temperature-scale pinning into the **normalization / units spine** (name
   TBD: extend scale assembly next to `Units` construction, or a small helper
   used by both `build_context` and reload paths).
2. Physics (or parameter specs) expose **what the EOS needs** — e.g. resolved
   `R_specific`, whether temperature is a free gauge — not a pre-instance
   `eos_temperature_scale` classmethod.
3. **`anchor_temperature`** becomes the implementation; delete or thin
   `eos_temperature_scale` on `BasePhysicsParameters` / compressible once call sites move.
4. **`pins_lattice_temperature`** (and with it the lattice guard) asks the same
   units helper, not `PhysicsParameters.eos_temperature_scale(...)` called with
   dummy `length=1, time=1`.

## Touch points (non-exhaustive)

| Area            | Today                                                                                                                                                                                                                                                                                                                                       |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Context build   | `build_context` ([`neurde/context/build.py`](https://github.com/khegazy/neurde/blob/main/neurde/context/build.py))                                                                                                                                                                                                                           |
| Physics hook    | `BasePhysicsParameters.eos_temperature_scale`, `CompressibleFluidsPhysicsParameters` override                                                                                                                                                                                                                                               |
| Flag            | `BasePhysics.pins_lattice_temperature` (`BasePhysics.__init__`, [`base/physics.py`](https://github.com/khegazy/neurde/blob/main/neurde/physics/base/physics.py))                                                                                                                                                                             |
| Simulator guard | `Simulator._check_lattice_unit_system` ([`solver.py`](https://github.com/khegazy/neurde/blob/main/neurde/simulation/simulator.py))                                                                                                                                                                                                           |
| Tests           | `tests/normalization/test_unit_invariance.py` (`test_the_temperature_scale_is_eos_derived`, `test_the_sod_temperature_scale_is_derived_from_air`), `tests/units/test_anchoring.py`, `tests/physics/test_registry.py` (`test_a_physics_without_an_equation_of_state_pins_no_temperature_scale`), `physics_table` in `tests/support/units.py` |
| Docs            | `docs/utils/normalization.qmd`, `docs/notes/issues/lattice_variance_named_temperature.md`                                                                                                                                                                                                                                                   |

## Acceptance sketch

- No `physics_cls.PhysicsParameters.eos_temperature_scale` in `build_context`.
- `anchor_temperature` is the one implementation of the relation; a test calls
  both entry points and compares them.
- Compressible (and any future thermal EOS) still get `R_l = 1` with the same
  numeric `characteristic_scales["temperature"]` as today for SI/CGS/lattice
  cases covered by invariance tests.

## Non-goals (for this issue)

- Renaming `characteristic_scales` vs flow scales (see
  [`flow_scales_vs_normalization_scales.md`](../plans/flow_scales_vs_normalization_scales.md)).
- Changing the key==name temperature recording policy (see
  [`isothermal_temperature_recorded_as_physical.md`](isothermal_temperature_recorded_as_physical.md)).
