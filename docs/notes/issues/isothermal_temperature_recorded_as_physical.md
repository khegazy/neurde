---
kind: issue
area: units
status: open
opened: 2026-09-03
---

# Isothermal physics record a lattice constant as a physical temperature

**Status:** open. Under a lattice run the recorded value is θ₀ = 0.333 labelled `T0`
(`LATTICE_SYMBOLS` in [`neurde/config/common/units.py`](https://github.com/khegazy/kinet/blob/main/neurde/config/common/units.py)),
which says "one third of the lattice temperature unit". Under a physical unit system
(SI/CGS/custom) the isothermal physics record a per-cell copy of a constant: `θ₀ C_u²`, a
velocity² in the run's units, under a `K` label. The temperature unit of these physics is
`C_u²` and no longer a free gauge
([isothermal_temperature_units_and_normalization.md](isothermal_temperature_units_and_normalization.md)),
so the number depends on the grid's velocity unit and on nothing else.

The numbers in the table below were measured under a free temperature gauge, which these
physics no longer have. The mechanism sections cite current code.

Four of the five physics record a `temperature` observable that is not a
temperature: it is the lattice reference temperature `theta_0 = 1/3`, multiplied
at recording time by whatever temperature characteristic scale the run happens to
carry, and written to disk under the SI/CGS unit label `"K"`. Because those
physics derive no temperature scale of their own, that scale is a **free gauge** —
so the recorded value can be dialled to any number by changing a knob that
provably does not affect the physics.

## Symptom

Recorded temperature is the product of a lattice constant and an unrelated gauge:

```
recorded_temperature = theta_0 * C_T          # theta_0 = 1/3 on D2Q9
```

Measured on a 2-step rollout of each physics' tracked case, varying only
`units.characteristic_scales.temperature` between 1.0 and 300.0:

| physics               | C_T requested | C_T realized | recorded T    | label | dynamics bit-identical? |
| --------------------- | ------------- | ------------ | ------------- | ----- | ----------------------- |
| `shallow_water`       | 1.0           | 1.0          | 0.333333      | K     | —                       |
| `shallow_water`       | 300.0         | 300.0        | **100.0**     | K     | yes (`height`)          |
| `weakly_compressible` | 1.0           | 1.0          | 0.333333      | K     | —                       |
| `weakly_compressible` | 300.0         | 300.0        | **100.0**     | K     | yes (`density`)         |
| `mhd`                 | 1.0           | 1.0          | 0.333333      | K     | —                       |
| `mhd`                 | 300.0         | 300.0        | **100.0**     | K     | yes (`density`)         |
| `acoustic`            | 1.0           | 1.0          | 0.333333      | K     | —                       |
| `acoustic`            | 300.0         | 300.0        | **100.0**     | K     | yes (`density`)         |
| `compressible_fluids` | 1.0           | 0.00348365   | genuine field | K     | —                       |
| `compressible_fluids` | 300.0         | 0.00348365   | genuine field | K     | yes                     |

The dynamics column is the point: for the four isothermal physics the primary
observable is **bit-identical** across the two runs while the recorded
temperature changes by exactly 300x. Nothing physical distinguishes the two
files, yet one claims 0.33 K and the other claims 100 K. The second is worse than
the first, because 100 K is a plausible-looking number that a reader has no way
to identify as an artifact.

`compressible_fluids` is the control and behaves correctly: its temperature scale
is derived from the ideal-gas equation of state, so the requested gauge is
**ignored** (0.00348365 in both runs) and its recorded temperature is a real
spatially-varying thermodynamic field. Its `"K"` label is truthful.

## Why

Two independent facts combine.

1. **The four physics have no thermodynamic temperature.** The hook that pins a
   temperature scale, `PhysicsParameters.eos_temperature_scale`
   (`BasePhysicsParameters.eos_temperature_scale` in
   [`neurde/physics/base/physics_parameters.py`](https://github.com/khegazy/kinet/blob/main/neurde/physics/base/physics_parameters.py)),
   returns `None` by default, and only the compressible parameters override it
   (`CompressibleFluidsPhysicsParameters` in
   [`neurde/physics/compressible_fluids/parameters.py`](https://github.com/khegazy/kinet/blob/main/neurde/physics/compressible_fluids/parameters.py)).
   The shallow-water, weakly compressible, MHD and acoustic parameters do not, so
   `BasePhysics.pins_lattice_temperature` is false for them
   (`BasePhysics.__init__` in [`neurde/physics/base/physics.py`](https://github.com/khegazy/kinet/blob/main/neurde/physics/base/physics.py)) and
   `build_context` leaves `C_T` at the free gauge
   ([`neurde/context/build.py`](https://github.com/khegazy/kinet/blob/main/neurde/context/build.py)). Shallow water has
   no thermodynamic temperature at all, only a formal placeholder for the lattice
   weights (`ShallowWaterPhysicsParameters.temperature` in
   [`neurde/physics/shallow_water/parameters.py`](https://github.com/khegazy/kinet/blob/main/neurde/physics/shallow_water/parameters.py)).
2. **They nonetheless publish `temperature` as a core observable**, whose value is
   the lattice constant. Shallow water, weakly compressible and MHD emit it from
   `ConstantTemperature.constant_temperature`
   ([`neurde/physics/common/isothermal.py`](https://github.com/khegazy/kinet/blob/main/neurde/physics/common/isothermal.py)):
   `physics_parameters.temperature`, the lattice reference temperature, which the
   frame transform leaves alone because it is lattice-native
   (`IsothermalPhysicsParameters.temperature` in
   [`neurde/physics/base/physics_parameters.py`](https://github.com/khegazy/kinet/blob/main/neurde/physics/base/physics_parameters.py);
   `ISOTHERMAL_NATIVE_PARAM_SPECS` in
   `neurde/units/param_frame.py`). Acoustic
   skips the parameter and emits the constant directly (the `temperature` entry of
   `Acoustic.get_observables` in
   [`neurde/physics/acoustic/physics.py`](https://github.com/khegazy/kinet/blob/main/neurde/physics/acoustic/physics.py)).

At recording time the observable is denormalized by the `temperature` scale
factor (the core quantity is declared with dimension `TEMPERATURE`,
the core quantity table in [`neurde/units/quantities.py`](https://github.com/khegazy/kinet/blob/main/neurde/units/quantities.py), so its factor is `C_T`) and
stamped with the temperature unit label.

## Scope

| physics                                 | `temperature` declared                                                                                                                  | value emitted                                      | source of the value           | affected |
| --------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- | ----------------------------- | -------- |
| `shallow_water`                         | `ShallowWater.variables` ([`physics.py`](https://github.com/khegazy/kinet/blob/main/neurde/physics/shallow_water/physics.py))            | `ConstantTemperature.constant_temperature`              | lattice `theta_0`             | **yes**  |
| `weakly_compressible_isothermal_fluids` | `variables` ([`physics.py`](https://github.com/khegazy/kinet/blob/main/neurde/physics/weakly_compressible_isothermal_fluids/physics.py)) | `ConstantTemperature.constant_temperature`              | lattice `theta_0`             | **yes**  |
| `mhd`                                   | `variables` ([`physics.py`](https://github.com/khegazy/kinet/blob/main/neurde/physics/mhd/physics.py))                                   | `ConstantTemperature.constant_temperature`              | lattice `theta_0`             | **yes**  |
| `acoustic`                              | `variables` ([`physics.py`](https://github.com/khegazy/kinet/blob/main/neurde/physics/acoustic/physics.py))                              | `Acoustic.get_observables` (`physics.py`) | `full_like(density, theta_0)` | **yes**  |
| `compressible_fluids`                   | `variables` ([`physics.py`](https://github.com/khegazy/kinet/blob/main/neurde/physics/compressible_fluids/physics.py))                   | genuine macroscopic field                          | the energy moment             | no       |

MHD is the one physics where a real scale is conceivable but unfinished rather
than absent in principle: a physical temperature scale would have to be derived
jointly with the magnetic-field / resistivity scales (the Alfvén speed couples B
to density).

## Why it matters: three consumers, not one

1. **Written to disk.** the recorder's `RecordPolicy` defaults to
   `("all",)` ([`neurde/fields/recording.py`](https://github.com/khegazy/kinet/blob/main/neurde/fields/recording.py); fed
   by `record_observables` in
   [`neurde/simulation/rollout_control.py`](https://github.com/khegazy/kinet/blob/main/neurde/simulation/rollout_control.py)), so the channel lands
   in every rollout file with its temperature label. Anyone reading a
   shallow-water dataset months later gets a temperature column for a physics with
   no temperature.
2. **Fed to learned equilibria as an input feature.** `core_observables` is what
   `input_observables: all` resolves to
   (`neurde/equilibrium_closures/__init__.py`),
   and `configs/dataloader/learned_closure_synthetic.yaml` sets exactly that. A
   spatially-constant channel carries no information, and its _magnitude_ moves
   with an unrelated config knob — so a model trained at one `C_T` sees a shifted
   feature at another.
3. **Dataset reconstruction.** `get_physics_core_observables` also drives
   `equilibrium_reconstruction_observables`
   ([`neurde/data/rollout/dataset.py`](https://github.com/khegazy/kinet/blob/main/neurde/data/rollout/dataset.py)).

## Why no test caught it

The temperature-gauge tests in
[test_unit_invariance.py](https://github.com/khegazy/kinet/blob/main/tests/normalization/test_unit_invariance.py)
(`test_a_user_temperature_scale_is_ignored_bit_exactly` and
`test_the_temperature_scale_is_eos_derived`) run the compressible sod
case, where the EOS overrides the gauge. The gauge-invariance tests of that file
vary the **density** gauge only (`test_density_gauge_invariance_is_bit_exact`). Among the isothermal physics only
acoustic varies the temperature gauge: the `xia-temperature-300` anchor of
`test_a_run_in_physical_units_is_its_lattice_twin` in
[`tests/physics/acoustic/test_units_free_space.py`](https://github.com/khegazy/kinet/blob/main/tests/physics/acoustic/test_units_free_space.py)
("a temperature gauge of 300 moves nothing but the temperature channel") runs the
gauge and compares the pressure, so it pins the physics against the gauge but does
not compare the `temperature` channel. For weakly compressible, MHD and shallow
water no test varies the temperature gauge, and the three-way unit-system suite
compares SI against CGS against lattice with the same temperature scale in every
leg, so the gauge dependence cancels in every comparison.

A temperature-gauge leg that also compares the `temperature` channel would fail
today on that channel alone while every other channel stayed bit-exact — which is
the cleanest possible statement of the defect, and worth adding regardless of which
option below is chosen.

## Options

1. **Rename the channel and declare it dimensionless.** Emit `lattice_temperature`
   (or `theta`) instead of `temperature` for the four physics, declared with
   dimension `None` in each physics' `quantities()` (a pure number, as
   `tau_thermal` is in
   `CompressibleFluids.quantities` in
   [`neurde/physics/compressible_fluids/physics.py`](https://github.com/khegazy/kinet/blob/main/neurde/physics/compressible_fluids/physics.py)).
   Keeps the channel available, stops the false unit and the gauge multiplication.
   Note a _label-only_ fix is **not** available: the unit table renders the label
   and the factor from one dimension per quantity name, and `temperature` is a
   core quantity with dimension `TEMPERATURE`, so a physics redeclaring it
   dimensionless raises `UnitDeclarationConflictError`
   (`neurde/units/table.py`). Costs a dataset
   regeneration and changes the learned feature vector.
2. **Drop `temperature` from `core_observables` for the four physics.** It is a
   constant; no information is lost. Simplest and most honest, but it changes the
   input-feature vector for any case using `input_observables: all`, so existing
   checkpoints for those cases stop loading.
3. **Give the physics a real temperature scale.** Let wc / MHD / acoustic author a
   physical isothermal temperature that pins `C_T = T_phys / theta_0`, making the
   `"K"` label truthful. Most work, and **unavailable for shallow water**, which
   has no thermodynamic temperature at all — so it cannot be the single answer.

Recommendation: option 1 if anyone wants the channel (it stays inspectable and
becomes honestly labeled), option 2 if nobody does. Option 3 is worth considering
only for MHD, where a joint derivation with the magnetic scales is the open piece.
Whichever is chosen, add the temperature-gauge test leg described above.

## Verifying

Run two rollouts of the same isothermal case under a physical system (SI), differing
only in `units.characteristic_scales.temperature` (read by
`UnitsConfig.temperature_gauge`,
[`neurde/config/common/units.py`](https://github.com/khegazy/kinet/blob/main/neurde/config/common/units.py)), 1.0 and 300.0.
The recorded `temperature` is `theta_0 * C_T` everywhere (0.333333 versus 100.0),
while `height` / `density` are bit-identical between the runs. This is the
measurement in the table above, not yet repeated on the current tree.

## Related

- [isothermal_temperature_units_and_normalization.md](isothermal_temperature_units_and_normalization.md)
  — the umbrella: the five readings of the isothermal temperature, of which this
  recording is one (S3).
- [lattice_variance_named_temperature.md](lattice_variance_named_temperature.md) —
  the lattice `temperature` is a velocity² (θ), the root of the same conflation.
- [eos_temperature_scale_belongs_in_normalization.md](eos_temperature_scale_belongs_in_normalization.md)
  — where the EOS-pinned temperature scale is assembled.
