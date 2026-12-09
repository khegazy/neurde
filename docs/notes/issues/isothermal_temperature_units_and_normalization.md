---
kind: issue
area: units
status: open
opened: 2026-10-11
---

# Isothermal physics state their temperature in a velocity² unit; what is still unsettled

**Scope:** the physics whose `temperature` is the lattice variance θ₀: `weakly_compressible_isothermal_fluids`,
`acoustic`, `mhd` and `shallow_water` (`BasePhysicsParameters.lattice_variance`).
`compressible_fluids` is not affected: its temperature is a field and its scale is pinned by
its equation of state.

## What holds

θ₀ is a velocity² (1/3 on D2Q9). The physics' temperature unit is therefore `C_T = C_u²`
(`eos_temperature_scale` of the lattice-variance physics), the gas constant and the heat
capacity ratio are 1, and `temperature`, `fluid_sound_speed` and `velocity_init` convert like
any other parameter: `θ₀ C_u²`, `sqrt(θ₀) C_u` and `Ma sqrt(θ₀) C_u` in the case's units
(`docs/utils/normalization.qmd`, "Per-physics hook"). An initializer that paints them seeds
the same lattice state under every unit system; `tests/physics/common/test_freestream.py`
runs the case's own initializer under lattice, SI and a scaled SI.

## What is unsettled

1. **The recorded channel.** The `temperature` observable of these physics is `θ₀` in the
   run's velocity² unit and is labelled `K`. Its options (label it as a velocity², or record
   none) are in
   [isothermal_temperature_recorded_as_physical.md](isothermal_temperature_recorded_as_physical.md).
2. **A stated temperature scale is replaced.** `units.characteristic_scales.temperature` is
   overwritten by `C_u²` for these physics without a message. Options: refuse a stated one
   (as `Simulator._check_lattice_unit_system` does under `units: lattice`), or accept it only when
   it equals `C_u²`.
3. **Naming.** θ (a velocity²) and T (kelvin) share one name:
   [lattice_variance_named_temperature.md](lattice_variance_named_temperature.md).
4. **`R_lat ≠ 1`.** The lattice-variance physics pin the gas constant at 1; a gas constant of
   another value is the compressible physics'
   ([eos_temperature_scale_belongs_in_normalization.md](eos_temperature_scale_belongs_in_normalization.md)).
5. **Tests.** The temperature channel is not compared across unit systems for weakly
   compressible, MHD and shallow water; only the seeded state is.

## Acceptance criteria

1. The recorded `temperature` of every lattice-variance physics carries a label that says
   what it is, or the channel is absent.
2. A case that states `characteristic_scales.temperature` under these physics is refused or reproduces `C_u²`.
3. The twin test (lattice against SI, through the case's own initializer) also covers
   MHD, shallow water and acoustic.
