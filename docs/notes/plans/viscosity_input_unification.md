---
kind: plan
area: units
status: open
opened: 2026-08-28
---

# Viscosity inputs: what each physics accepts, and what is still open

The directive this note tracks:

> Compressible, and all physics for that matter, should be able to accept both
> dynamic and kinematic viscosity from the input/ICs. Then each physics should
> select the viscosity most natural to it or calculate it from the other.

Compressible accepts either form; the other physics each accept their own subset.
What remains is a uniform input rule across physics (§1), the per-physics
validation in §5, and time-dependent viscosity (§6).

## 1. Current state

A compressible case authors exactly one of `dynamic_viscosity`, `kinematic_viscosity`
and `reynolds` (with `mach`); two are refused at compose
([parameters.py](https://github.com/khegazy/neurde/blob/main/neurde/physics/compressible_fluids/parameters.py), `_one_viscosity_input`),
and a non-positive viscosity, Reynolds number or Prandtl number is refused. The
freestream closure derives the rest: `freestream_hold: reynolds` sets `nu = u L / Re`
and `mu = rho_ref nu`; `freestream_hold: viscosity` derives `reynolds`
(`_closed_freestream` in [freestream.py](https://github.com/khegazy/neurde/blob/main/neurde/physics/base/freestream.py)).
The compose-closed block carries all of them and is not held to one. A kinematic
viscosity without a closure gives `mu = rho_ref nu` the same way
([parameters.py](https://github.com/khegazy/neurde/blob/main/neurde/physics/compressible_fluids/parameters.py),
`from_case_parameters`); a case with no viscosity at all raises there.
`testing/control_steady_stop` authors `kinematic_viscosity: 0.01` with
`freestream_hold: viscosity` and no Reynolds number.

| Physics                                 | Natural variable                                                                                                                                                                                                                           | Accepts                                                                                                                                                                                                                                                                                                                       | Rule on the input                                                                                                                                                                                                                                                                                                                                                 |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `compressible_fluids`                   | dynamic (`tau = 1/2 + mu/p`, [Saadat2019] Eq. 40; [physics.py](https://github.com/khegazy/neurde/blob/main/neurde/physics/compressible_fluids/physics.py), `relaxation_time`; the DUGKS solver reads the same `mu/p` as `relaxation_time`) | `dynamic_viscosity`, `kinematic_viscosity` or `reynolds`                                                                                                                                                                                                                                                                      | Exactly one is authored; the closure derives the rest.                                                                                                                                                                                                                                                                                                            |
| `weakly_compressible_isothermal_fluids` | kinematic                                                                                                                                                                                                                                  | `reynolds` only, a required positive field ([parameters.py](https://github.com/khegazy/neurde/blob/main/neurde/physics/weakly_compressible_isothermal_fluids/parameters.py), `WeaklyCompressibleParameters`)                                                                                                                  | `nu_l = velocity_init · N_x / reynolds`                                                                                                                                                                                                                                                                                                                           |
| `shallow_water`                         | kinematic                                                                                                                                                                                                                                  | `kinematic_viscosity` or `reynolds`; `bulk_viscosity_ratio` $\eta/\nu$ optional; `tau = 1/2 + nu/(P0/h)`, constant for `pressure_split: lattice`, per cell for `hydrostatic`                                                                                                                                                  | Rejects both at once (`_one_viscosity_input` in [parameters.py](https://github.com/khegazy/neurde/blob/main/neurde/physics/shallow_water/parameters.py)); with neither, the composed config carries `DEFAULT_KINEMATIC_VISCOSITY = 0.01` (same file), by design, so what runs is what the config says (`test_a_case_with_no_viscosity_composes_the_default_one`). |
| `mhd`                                   | kinematic                                                                                                                                                                                                                                  | `kinematic_viscosity` or `reynolds`                                                                                                                                                                                                                                                                                           | Exactly one, enforced with the magnetic pair (`MhdParameters._mhd_transport_one_of` in [parameters.py](https://github.com/khegazy/neurde/blob/main/neurde/physics/mhd/parameters.py)).                                                                                                                                                                            |
| `acoustic`                              | kinematic                                                                                                                                                                                                                                  | `kinematic_viscosity` only: required and positive, unless the medium is a field (`AcousticFieldMedium`), where it must be unset and each cell's viscosity follows from the field's relaxation time ([parameters.py](https://github.com/khegazy/neurde/blob/main/neurde/physics/acoustic/parameters.py), `AcousticParameters`) | Lattice value, independent of the grid.                                                                                                                                                                                                                                                                                                                           |

WCI, shallow water, acoustic and MHD share `ViscousPhysics`
([common/viscous.py](https://github.com/khegazy/neurde/blob/main/neurde/physics/common/viscous.py)): the viscous time `nu_l / theta_0`
is stated from the parameters in the solver's units at each collision, never kept, and
`tau = 1/2 +` that on the lattice. A viscosity that asks for a time below the floor is
kept at the floor by the collision and warned about by a `viscous time` row
(`viscous_time_checks`), not raised. Runtime control does not drive a physics'
parameters (see [runtime control](../../utils/runtime-control.qmd)).

Tracked-case inventory (every compressible case is `units: lattice` with
`reference.density = 1`): sod, lax, sedov, shu_osher and the other 1-D benchmarks
author `dynamic_viscosity`; the cylinder, IBM and motion cases author `reynolds` with
`mach`; `li/*`, `lodi/*` and `testing/control_steady_stop` author `kinematic_viscosity`
with `freestream_hold: viscosity`; TGV / HIT / doubly_periodic / kolmogorov / MHD /
shallow water author `reynolds`.

## 2. What is not uniform

The directive asks for every physics to accept both forms. Compressible does; WCI,
shallow water, MHD and acoustic each take only their natural one. Whether to accept
the other through a shared `resolve_viscosity` is open and tied to §6: for the
constant-density physics `mu = rho nu` with a constant `rho`, so a conversion is a
multiplication by the reference density; for the others it is the §3 choice.

## 3. The conversion algebra, and what the choice costs

Notation: μ dynamic viscosity, ν kinematic, ρ density, $R_{\mathrm{lat}}$ lattice
gas constant, θ lattice temperature, subscript $l$ the lattice frame; $\mu = \rho\,\nu$.

$$
\tau_F \;=\; \tfrac{1}{2} + \frac{\mu_l}{p_l},
\qquad p_l = \rho_l R_{\mathrm{lat}} T_l
\tag{1}
$$

$$
\tau \;=\; \tfrac{1}{2} + \frac{\nu_l}{\theta}
\tag{2}
$$

Eq. (1) is [Saadat2019] Eq. 40; Eq. (2) is the athermal Chapman–Enskog form
([Qian1992]; [Latt2008] Sec. 2.4; [Krueger2017] Ch. 4). Substituting
$\mu = \rho\nu$ into (1), the density cancels:

$$
\tau_F \;=\; \tfrac{1}{2} +
\frac{\rho_l\,\nu_l}{\rho_l R_{\mathrm{lat}} T_l}
\;=\; \tfrac{1}{2} + \frac{\nu_l}{R_{\mathrm{lat}} T_l}
\tag{3}
$$

At the reference state with $\rho_{\mathrm{ref},l} = 1$ the conversions
$\mu_l = \rho_{\mathrm{ref},l}\,\nu_l$ and $\nu_l = \mu_l/\rho_{\mathrm{ref},l}$ are
multiplications by one, so mu = nu is exact there. The compressible planner uses
the same convention: `nu_l = u_l · n_x / reynolds`, `tau_f = 0.5 + nu_l / θ`
(`CompressibleGridOptimizer.optimize` in [optimize_grid.py](https://github.com/khegazy/neurde/blob/main/neurde/physics/compressible_fluids/optimize_grid.py)),
and the freestream closure sets `mu = rho_ref nu`
(`_closed_freestream` in [freestream.py](https://github.com/khegazy/neurde/blob/main/neurde/physics/base/freestream.py)).
The code takes $\mu = \rho_{\mathrm{ref}}\,\nu$ with `reference.density` in the case's
units, so the relation is exact in any unit system and equals the lattice-frame one
at $\rho_{\mathrm{ref}} = 1$; a case that states no reference density is taken at
unit density. Every tracked compressible case is `units: lattice` with
`reference.density = 1`.

**What converting to the natural variable means physically.** Pinning μ constant
and pinning ν constant describe different fluids wherever density varies: under
(1), $\nu = \mu/\rho$ varies in space and time; under (3), $\mu = \rho\nu$ does. A
Reynolds- or ν-specified compressible case is therefore reinterpreted as the
constant-μ fluid whose viscosity matches at the reference state. Re is matched
exactly there; away from it the local effective Re follows the constant-μ law.
For gases a constant-ish μ(T) (Sutherland-type) is the physical convention, which
is why compressible LBM formulations pin μ ([Saadat2019] Eq. 40). For the kinematic
physics the distinction is moot: shallow water and MHD have constant density by
construction, and WCI's density varies at O(Ma²), the order of the model's own
error. The relation between the dimensionless numbers and the tau laws is in
[docs/utils/normalization.qmd](../../utils/normalization.qmd) and
[docs/kinetic-theory/compressible.qmd](../../kinetic-theory/compressible.qmd).

The scale-factor registry has `kinematic_viscosity` (L²/t) and `dynamic_viscosity`
(m·L^(2−D)/t) and deliberately no bare `viscosity`
(the core quantity table in [neurde/units/quantities.py](https://github.com/khegazy/neurde/blob/main/neurde/units/quantities.py)).

## 4. The `kinematic_viscosity_lattice` attribute

**Decision taken** (commit b872552ac): the lattice kinematic viscosity ν_l is readable on
every physics as `kinematic_viscosity_lattice`, a read-only property of `BasePhysics`
([base/physics.py](https://github.com/khegazy/neurde/blob/main/neurde/physics/base/physics.py)). It is stated when asked, from
the parameters now in force in the solver's units and the grid, never kept, and is `None`
for a physics with no kinematic viscosity.
`test_the_lattice_viscosity_is_declared_on_every_physics`
([test_physics_contract.py](https://github.com/khegazy/neurde/blob/main/tests/physics/test_physics_contract.py)) pins that. It
is a property of the physics, not a parameter, because for a Reynolds-specified case it
depends on the grid (ν_l = u_l · N / Re). The earlier plan to delete it in favor of one
global viscosity variable is not pursued. The physical stake of a single global μ-versus-ν
choice stays as recorded in §3.

**Definitions.**

| Site                                                                                                                                             | Value                                                                                                                                                     | Read by that physics?                                                                                                    |
| ------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `ViscousPhysics` (WCI, shallow water, acoustic, MHD), [viscous.py](https://github.com/khegazy/neurde/blob/main/neurde/physics/common/viscous.py) | `resolve_kinematic_viscosity(length)` of the solver-unit parameters, on `reynolds_length`                                                                 | Yes: `viscous_times` takes `nu / theta_0` of it (the acoustic medium states its per-node one in `relaxation_viscosity`). |
| MHD, [physics.py](https://github.com/khegazy/neurde/blob/main/neurde/physics/mhd/physics.py)                                                     | the BGK one for the hydrodynamic population; `resistivity` (from `resolve_magnetic_resistivity`) is stated beside it for `Gmag` (`companion_viscosities`) | Yes: both relax by their viscous time.                                                                                   |
| Compressible override, [physics.py](https://github.com/khegazy/neurde/blob/main/neurde/physics/compressible_fluids/physics.py)                   | the physics parameters' `kinematic_viscosity` (the case's, or the freestream closure's), `None` otherwise                                                 | No: tau reads `dynamic_viscosity`.                                                                                       |
| `BasePhysics` default                                                                                                                            | `None`                                                                                                                                                    | —                                                                                                                        |

**Readers outside the physics.**

1. Linear (Bassenne) forcing, `LinearForcingTerm._kinematic_viscosity` in
   [linear.py](https://github.com/khegazy/neurde/blob/main/neurde/forcing/laws/linear.py).
2. The analytic f_neq seed of the Taylor-Green vortex and of the HIT initializers, on one rank and on several,
   `non_equilibrium_from_strain` in
   [non_equilibrium.py](https://github.com/khegazy/neurde/blob/main/neurde/initialization/non_equilibrium.py),
   and `main` in `simulations/homogeneous_isotropic_turbulence/scripts/hit_forced_statistics.py`.
3. Tests:
   [test_compressible_fluids.py](https://github.com/khegazy/neurde/blob/main/tests/physics/compressible_fluids/test_compressible_fluids.py)
   (`test_the_lattice_viscosity_is_the_kinematic_one_the_case_states`),
   [test_viscous.py](https://github.com/khegazy/neurde/blob/main/tests/physics/common/test_viscous.py),
   [test_shallow_water.py](https://github.com/khegazy/neurde/blob/main/tests/physics/shallow_water/test_shallow_water.py),
   [test_linear.py](https://github.com/khegazy/neurde/blob/main/tests/forcing/laws/test_linear.py).

`resolve_kinematic_viscosity_lattice`
([parameter_resolvers.py](https://github.com/khegazy/neurde/blob/main/neurde/solver/lbm/boundaries/parameter_resolvers.py))
does not consult the attribute: the viscous characteristic outflow computes
`dynamic_viscosity / <ρ>` from the current observables.

Docs that mention it: [docs/units/index.qmd](../../units/index.qmd) and
[docs/tutorials/physics-authoring.qmd](../../tutorials/physics-authoring.qmd).

## 5. Missing physics-parameter validation

Every physics should get its physics-parameter validation functions. A physics'
parameters are checked in three places:

1. **Pydantic `model_validator`s** on `<Physics>Parameters` run when the YAML is
   parsed. `validate_compose_closed`
   ([base/schema.py](https://github.com/khegazy/neurde/blob/main/neurde/config/physics/base.py)) re-runs them after
   the freestream closure fills fields in.
2. **`BasePhysics.validation_checks(plan)`**
   ([base/physics.py](https://github.com/khegazy/neurde/blob/main/neurde/physics/base/physics.py), called from
   `startup_validation` in [simulator/scales.py](https://github.com/khegazy/neurde/blob/main/neurde/simulation/scales.py)) returns
   `CheckResult` rows for the startup validation. It runs after the grid is known,
   so it can check grid-dependent values such as tau.
3. **`BasePhysics.rollout_checks(fields)`**, for what only the step knows: on a
   finite-volume step, which settles no scale report, the viscous times against the
   floor of the step's own `dt` (`SingleRelaxationBGK.rollout_checks`).

| Physics                                 | Has                                                                                                                                                                                                                                                                                                                                   | Lacks                                                                                |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| `compressible_fluids`                   | Warns when several gas-constant inputs are set. Exactly one of `dynamic_viscosity` / `kinematic_viscosity` / `reynolds`. Positive viscosities, Reynolds number and Prandtl number. Compose-closed model requires `prandtl` and a viscosity.                                                                                           | Positivity of γ − 1. tau_F > 1/2 at the reference state.                             |
| `weakly_compressible_isothermal_fluids` | `reynolds` and `mach` are required fields. Rejects `fluid` / `molar_mass` without `gas_temperature`. `validation_checks` runs the isothermal c_s² guard (`IsothermalPhysics.validation_checks` in [isothermal.py](https://github.com/khegazy/neurde/blob/main/neurde/physics/common/isothermal.py)); `reynolds` is positive.          | A floored viscous time is warned about (`viscous time` row), not raised.             |
| `shallow_water`                         | Rejects `fluid` / `molar_mass` and both viscosity inputs at once. `validation_checks` override: `wave celerity limit` and `reference velocity limit` rows, on top of the viscous-time rows.                                                                                                                                           | A raised error for a viscous time below the floor instead of the warning.            |
| `mhd`                                   | Exactly one of `reynolds` / `kinematic_viscosity` and one of `prandtl_m` / `magnetic_resistivity`. Rejects `fluid` / `molar_mass`. `validation_checks` runs the isothermal c_s² guard. Positive transport inputs. One `viscous time` WARN row for the hydrodynamic population and one for `Gmag`.                                     | A raised error, instead of the warning, for a viscous time below the floor.          |
| `acoustic`                              | `kinematic_viscosity` required and positive (unset for a field medium, whose `relaxation_time` must exceed 1/2); the grid optimizer raises for tau <= 1/2 (`AcousticGridOptimizer.optimize` in [optimize_grid.py](https://github.com/khegazy/neurde/blob/main/neurde/physics/acoustic/optimize_grid.py)); viscous-time rows as above. | Positivity of the reference density and sound speed, if the user wants them checked. |

**Suggested shape (not decided).** Put each rule where its information first
exists. Input-shape rules (exactly one viscosity form, required companions such as
`reference.length` for `reynolds`) go in the Pydantic validators, so they fail at
compose. Value bounds that need the grid (tau > 1/2, positivity of derived ν_l) go
in `validation_checks`, so they appear in the startup report.

## 6. Time-dependent viscosity

**The user's prerequisite:** "update the viscosities in physics where it is time
dependent, like compressible."

**Compressible.** The collision already uses the time-dependent value:
$\tau_F = 1/2 + \mu_l / p_l$ is evaluated per cell and per step
(`CompressibleFluids.relaxation_time` in [physics.py](https://github.com/khegazy/neurde/blob/main/neurde/physics/compressible_fluids/physics.py)),
with μ constant. The kinematic viscosity ν(x, t) = μ / ρ(x, t) therefore varies in
space and time. The scalar `kinematic_viscosity_lattice` is the case's ν, stated from the
parameters when asked, and is only the reference-state value. Readers that need ν
get it inconsistently:

- The viscous characteristic outflow recomputes μ / ⟨ρ⟩ (a domain mean) on every
  call (`resolve_kinematic_viscosity_lattice` in [parameter_resolvers.py](https://github.com/khegazy/neurde/blob/main/neurde/solver/lbm/boundaries/parameter_resolvers.py)).
- The linear forcing reads the physics' reference-state scalar. That is
  correct for WCI, where ν is constant. It would be wrong for a compressible case.

**Other physics.** In WCI, shallow water and MHD, ν is constant during a rollout.
Density is constant in shallow water and MHD, and WCI's density varies only at O(Ma²).

**A viscosity that follows the state** (an oil whose ν falls as it heats) is not a
parameter: a parameter is one value for the whole domain, and the temperature that sets ν
varies in space. It is a closure that writes the per-cell relaxation time from the local
state each step, as compressible's already does from μ and p.

**Open questions:**

1. **What does "time dependent" cover?** The state-dependent ν(x, t) = μ / ρ above.
2. **Where should a per-step ν live?** Under the repo's rule that what a class
   returns goes in a `Fields` partition with a unit, a ν(x, t) consumed by the
   forcing and the outflow would be a field, not a physics attribute (a reading of
   `CLAUDE.md`, "Where a value lives").
3. **Is a μ(T) law (Sutherland-type) now in scope?** §7 still lists it as out of
   scope.

## 7. Out of scope

MHD's magnetic resistivity / magnetic Prandtl resolution (same shape of problem,
separate transport coefficient — [Dellar2002]); temperature-dependent μ(T)
(Sutherland-type laws); the obstacle-family physical-units issue
([obstacle_case_physical_units.md](../issues/obstacle_case_physical_units.md)).
