---
kind: issue
area: units
status: open
opened: 2026-09-29
---

# The lattice's "temperature" is a velocity², and `R_lat = 1` hides the difference

**Status: OPEN — naming defect today, latent correctness defect the moment
`R_lat ≠ 1`.** Raised September 2026 while reviewing
`Lattice.reference_sound_speed`. No number the code produces today is wrong,
because every current physics arranges for the lattice gas constant to be exactly 1
(§3). The defect is that two different quantities share the name `temperature`:

- **θ, the kinetic temperature.** It is the variance of the particle-velocity
  distribution, and its units are velocity².
- **T, the thermodynamic temperature.** Its units are kelvin (or the run's
  temperature unit).

The lattice API — weights, peculiar velocities, the positivity window and the
reference sound speed — needs θ. Every caller hands it T. The two are equal only
when `R_lat = 1`.

## TL;DR

- `Lattice.reference_temperature` (`T_L`) is defined by the weights' second
  moment, so its units are velocity². It plays the role of `R·T`, not `T`.
- **Why `reference_sound_speed = sqrt(T_L)` is correct.** Writing `sqrt(R·T_L)`
  would count R twice if `T_L` is read as a velocity². If `T_L` is instead read as a
  temperature in a unit system where `R_lat = 1`, the extra R is a factor of 1 and
  changes nothing.
- **Where the code relies on `R_lat = 1`.** The §3.2 call sites pass the
  thermodynamic `temperature` observable to `lattice.weights(...)` and
  `lattice.peculiar_velocities(...)`. Both functions need θ = R·T. Other
  code in the same physics writes R out explicitly (pressure, enthalpy, the τ
  denominator). The convention is therefore mixed, and it holds only because
  `R_lat = 1`.
- **When that would stop holding.** Future work that frees `R_lat` would break it:
  gas mixtures, isothermal physics run at a physical temperature, or relaxing the
  equation-of-state-derived temperature scale. The equilibrium's momentum flux
  would then disagree with the pressure by a factor of `R_lat`.
- **Proposal (§6):**
  - The lattice speaks only θ.
  - The physics owns the single conversion θ = R·T.
  - θ gets units of velocity² in the unit table.
  - `T_L` → `θ_L` and `T_0` become separate names.
  - A side effect is that temperature becomes a free gauge, like density.

## 1. What `T_L` is, and why its units are velocity²

The continuous Maxwellian in D dimensions is

$$
f^{\mathrm{eq}}(\mathbf c) = \rho\,(2\pi RT)^{-D/2}
\exp\!\left(-\frac{|\mathbf c-\mathbf u|^2}{2RT}\right).
\tag{1}
$$

R and T appear only as the product RT. Its second central moment is

$$
\int f^{\mathrm{eq}}\,(c-u)_\alpha (c-u)_\beta\,d\mathbf c = \rho\,RT\,\delta_{\alpha\beta},
\tag{2}
$$

so RT is the variance of the velocity distribution, with units of m²/s². A velocity
set replaces the integral with a quadrature. In the rest frame (u = 0, ρ = 1) this
gives

$$
\sum_i w_i\,c_{i\alpha}\,c_{i\beta} = T_L\,\delta_{\alpha\beta}.
\tag{3}
$$

The weights are dimensionless and sum to 1, while the $c_i$ are velocities, so the
left side of Eq. (3) is a velocity². $T_L$ is therefore a velocity²,
namely the variance the quadrature is designed for. Eq. (3) is the
standard isotropy condition that defines $c_s^2 = T_L$ (Qian, d'Humières &
Lallemand, 1992, _EPL_ 17, 479). The Hermite construction makes the
identification explicit: velocities are scaled by $\sqrt{RT_0}$ before the
Gauss–Hermite nodes are chosen (Shan, Yuan & Chen, 2006, _J. Fluid Mech._ 550,
413; the exact equation has not been re-checked for this issue).

**What the code confirms:**

- **Measured.** At the reference temperature, the second moment of the weights is
  exactly `reference_temperature`: 1/3 per axis for D2Q9 and 1/3 for D1Q3. D2Q16
  could not be checked the same way, because its base `_weight_calculator` raises
  `NotImplementedError`.
- **The weight formulas only make sense for a velocity².** D1Q3's
  `_weight_calculator` is `w_0 = 1 - T`, `w_{±1} = T/2`. Adding a pure number to T
  is meaningful only if T is measured in (Δx/Δt)². The second moment of these
  weights over `c = (0, ±1)` is exactly T, so the argument is the variance. D2Q9's
  weights are products of the D1Q3 factor, and the same holds.
- **The repo already says so.**
  `test_lattice_vorticity_is_independent_of_the_thermodynamic_gas_properties` in
  [`tests/calculators/test_stencil.py`](https://github.com/khegazy/neurde/blob/main/tests/calculators/test_stencil.py)
  says the correct vorticity divisor is "the weights' own second moment theta_0
  ([Ramadugu2013] Eq. 9), a lattice constant", independent of gamma and R.

## 2. Why `sqrt(R · T_L)` would count R twice

For an ideal gas the isothermal sound speed satisfies $c_s^2 = RT$, and the
lattice quantity equal to $RT$ is $T_L$. So:

$$
c_s^2 = T_L \quad\text{(correct)}, \qquad
c_s^2 = R\,T_L = R\,(RT) \quad\text{(R counted twice)}.
\tag{4}
$$

In units, $R$ is m²/(s² K), so $R\,T_L$ has units of m⁴/(s⁴ K). That is not a
velocity² unless $R$ is dimensionless and equal to 1.

There is a second, equally self-consistent reading: `T_L` is a temperature in a
unit system chosen so that `R_lat = 1`. In that system temperature and velocity²
share a unit, and `sqrt(R_lat · T_L) = sqrt(T_L)` holds identically. neurde is
built on this second reading (§3). The objection to it is not arithmetic. It is
that:

- a variable named `temperature` should carry a temperature, and
- the reading is valid for only one value of `R_lat`.

## 3. How the code relies on `R_lat = 1` today

### 3.1 Where `R_lat = 1` is enforced

| Physics family                          | Mechanism                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| --------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `compressible_fluids`                   | `CompressibleFluidsPhysicsParameters.eos_temperature_scale` ([`neurde/physics/compressible_fluids/parameters.py`](https://github.com/khegazy/neurde/blob/main/neurde/physics/compressible_fluids/parameters.py)) sets `C_T = C_x² / (R_phys C_t²) = C_u² / R_phys` ("option D2"), so `R_lat = R_phys · C_T / C_u² = 1`. Called from `build_context` ([`neurde/context/build.py`](https://github.com/khegazy/neurde/blob/main/neurde/context/build.py)) on **every** unit system; under `lattice` / `none`, where every scale is 1, `build_context` raises when the pinned scale is not 1. |
| weakly compressible, MHD, shallow water | Weakly compressible's `from_case_parameters` sets `R_specific = 1` and `specific_heat_ratio = 1` (`WeaklyCompressibleFluidsPhysicsParameters` in [`parameters.py`](https://github.com/khegazy/neurde/blob/main/neurde/physics/weakly_compressible_isothermal_fluids/parameters.py)); MHD and shallow water take both from the authored parameters, whose default is 1.0. All three set `temperature = lattice.reference_temperature` (`IsothermalPhysicsParameters` for weakly compressible and MHD; `ShallowWaterPhysicsParameters` for shallow water).                                  |
| weakly compressible, MHD                | Startup guard `temperature · R_specific · γ == reference_temperature`: `check_isothermal_cs2_for_physics` ([`neurde/units/validation.py`](https://github.com/khegazy/neurde/blob/main/neurde/units/validation.py)), reached through `IsothermalPhysics.validation_checks` ([`neurde/physics/common/isothermal.py`](https://github.com/khegazy/neurde/blob/main/neurde/physics/common/isothermal.py)). Shallow water takes `ConstantTemperature` alone and has no such guard.                                                                                                              |

**Checked for this issue:** a compressible case that authors `R_specific = 0.5`
under a physical unit system gets `T_scale = 2.0` (at unit length and time
scales), and therefore `R_lat = 1.0`. Under `units: lattice` and `none` the pinned
scale is not 1, and `build_context` raises `ValueError` instead (pinned by
`test_a_gas_constant_other_than_one_is_refused_under_the_lattice_system` in
[`tests/context/test_build.py`](https://github.com/khegazy/neurde/blob/main/tests/context/test_build.py)). So
`R_lat ≠ 1` cannot be reached through the compressible physics as the code stands:
physical systems pin it to 1 and lattice systems reject it.

Under D2, one lattice temperature unit is `C_u² / R_phys` kelvin. This is why the
lattice-frame `temperature` observable is numerically θ. [docs/kinetic-theory/compressible.qmd](../../kinetic-theory/compressible.qmd)
("Frames") states the convention and attributes it to [Frapolli2020] §2.1.

### 3.2 Where T is passed but θ is needed

These call sites pass the thermodynamic `temperature` (or
`reference_temperature` used as a temperature) where the formula needs the
variance. Each one is correct only while `R_lat = 1`.

| Consumer                                                                                                                                                                                                                                                                                                                                                                             | Needs                                           | Call sites (non-exhaustive)                                                                                                                                                                                                                                                                                                                                                                                                          |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `lattice.weights(·)` (D1Q3 / D2Q9 / D3Q19 / D3Q27 `_weight_calculator`)                                                                                                                                                                                                                                                                                                              | θ (the weights are polynomials in the variance) | `compressible_fluids/physics.py` (`weights(temperature)`), `equilibriums/numeric/{entropic,levermore,levermore_isothermal,polynomial}.py`, `equilibriums/learned-closures/renormalization.py`, `stability/numeric/entropic.py`, `stability/learned/{deq,entropy_root_deq}.py`, `forcing/{guo,multipole,energy_ibm}.py`, `walls/manager.py`, `numerics/calculator/__init__.py`, `evaluation/metrics.py`, `viz/plotters/evaluation.py` |
| `lattice.temperature_window()`                                                                                                                                                                                                                                                                                                                                                       | θ (positivity is a property of the variance)    | stability checks in `neurde/units/validation.py` (`check_temperature_reference` in [`neurde/units/validation.py`](https://github.com/khegazy/neurde/blob/main/neurde/units/validation.py)) and the compressible grid optimizer                                                                                                                                                                                                       |
| `IsothermalPhysicsParameters.temperature` ([`neurde/physics/base/physics_parameters.py`](https://github.com/khegazy/neurde/blob/main/neurde/physics/base/physics_parameters.py); shallow water sets its own, `ShallowWaterPhysicsParameters` in [`parameters.py`](https://github.com/khegazy/neurde/blob/main/neurde/physics/shallow_water/parameters.py)) = `reference_temperature` | T₀ = θ_L / R                                    | `from_case_parameters` of weakly compressible, MHD and shallow water                                                                                                                                                                                                                                                                                                                                                                 |
| Docs: `T_ref,p = θ₀ · C_T`                                                                                                                                                                                                                                                                                                                                                           | T₀ = θ₀ C_u² / R_phys                           | [compressible.qmd](../../kinetic-theory/compressible.qmd), "Default convection velocity"                                                                                                                                                                                                                                                                                                                                             |

### 3.3 Where R is written out explicitly

The same physics write R out in other places:

- `get_pressure`: `p = R_specific ρ T` (`compressible_fluids/physics.py`).
- Enthalpy `H = E + R_specific T`.
- `Cv = R / (γ - 1)`.
- `fluid_sound_speed = sqrt(γ R T)`.
- The collision-time denominator `ρ R_lat T` ([Saadat2019] Eq. 40, as written in
  compressible.qmd "so the relation holds for any R").

The convention is therefore **mixed**: half the formulas are general in R and half
silently assume `R = 1`. The code is only consistent where the two halves meet,
which is at `R_lat = 1`.

## 4. What breaks if `R_lat ≠ 1`

The consequences below are derived from the formulas in §3. None was measured,
because §3.1 means the current code cannot reach this state.

1. **Momentum flux and pressure disagree.** The weights are built at θ = T instead
   of θ = R·T. The equilibrium's second moment is then ρ T_l, while the pressure,
   the enthalpy and the τ denominator use ρ R_lat T_l. The recovered sound speed is
   off by `sqrt(R_lat)`, and the recovered viscosity is inconsistent with the
   collision time.
2. **The positivity window has the wrong units.** `temperature_window()` bounds a
   variance but is compared against a temperature.
3. **Isothermal reference temperatures are wrong.** Setting
   `temperature = reference_temperature` gives T₀ = θ_L instead of θ_L / R.
4. **The isothermal guard's form survives, but its inputs change meaning.**
   `T R γ == θ_L` (`check_isothermal_cs2_for_physics`) is already the θ = R·T form. It includes a γ that the isothermal
   sound speed does not have; this is harmless while γ = 1 is enforced.

**Changes that would make `R_lat ≠ 1`:**

- **Gas mixtures / multiple species.** Each species has `R_s = k_B / m_s`. The
  species share one T but have different variances `θ_s = R_s T`. No single
  `C_T` can set every `R_s,lat = 1`, so this case cannot be absorbed by a gauge
  choice. It is the strongest reason to fix the convention rather than keep
  pinning.
- **Isothermal physics at a physical temperature.** Examples are isothermal air at
  300 K, or recording a meaningful temperature, as in
  [isothermal_temperature_recorded_as_physical.md](isothermal_temperature_recorded_as_physical.md).
  Then T₀ comes from the case, R from the fluid, and θ_L from the lattice.
- **Relaxing D2.** Choosing `C_T` for readability, or because a unit system wants
  it fixed, instead of deriving it from R.
- **Learned components that consume `temperature`** (learned closure, stability networks).
  A model trained with one R and applied to another fluid sees a different input
  distribution for the same physical state. _Conjecture: not investigated._

A related measurement was recorded in June 2026 on branch `unit_tests`, before the
units reorganization, and has not been re-measured for this issue. A
temperature-only gauge change (C_T × 4) with a fixed physical initial condition was
**not** invariant: the density differed by about 1.9e-2 after one step. That
failure is what motivated D2. In the terms of this issue, it is failure (1) above:
changing C_T moved R_lat away from 1 while the weights still consumed T.

## 5. Names: θ_L, θ, T, T₀

The fix starts with four names that are currently collapsed into two
(`temperature`, `reference_temperature`):

| Symbol | Meaning                                                           | Units       | Currently spelled                                                              |
| ------ | ----------------------------------------------------------------- | ----------- | ------------------------------------------------------------------------------ |
| θ      | kinetic temperature = velocity variance = R T = p / ρ             | velocity²   | `temperature` (at every lattice call site)                                     |
| θ_L    | the velocity set's design variance (1/3 integer sets, 1 GH4 sets) | velocity²   | `reference_temperature` (`T_L`)                                                |
| T      | thermodynamic temperature                                         | temperature | `temperature` (observable, EOS, recording)                                     |
| T₀     | the fluid's reference thermodynamic temperature                   | temperature | `reference.temperature` (compressible) or `reference_temperature` (isothermal) |

The relations between them, in the lattice frame, are

$$
\theta = R_\mathrm{lat}\,T, \qquad
T_0 = \theta_L / R_\mathrm{lat}, \qquad
R_\mathrm{lat} = R_\mathrm{phys}\,C_T / C_u^2 ,
\tag{5}
$$

and the reference sound speed is $c_s = \sqrt{\theta_L} = \sqrt{R\,T_0}$. Both
forms are correct once θ and T are separate quantities, which answers the original
question.

## 6. Proposed fix

_This is a proposal by the author of this issue, not taken from a reference._

1. **The lattice speaks only θ.**
   - Rename `reference_temperature` → a θ-named `ClassVar` (e.g.
     `reference_variance`; the name is still open).
   - `weights(θ)`, `peculiar_velocities(u, θ)` with scale `sqrt(θ / θ_L)`,
     and a θ window in place of `temperature_window()`.
   - `reference_sound_speed = sqrt(θ_L)` is unchanged.
   - The lattice holds no R. It stays fluid-independent, a class-level fact that
     `build_context` can read without an instance.
2. **The physics owns the single conversion θ = R·T.**
   - One producer, e.g. a `kinetic_variance(observables)` method on the physics, or
     a derived `Fields` observable.
   - Every call site in §3.2 reads θ from it rather than passing `temperature`.
     Isothermal physics return the constant θ_L.
3. **θ gets its own entry in the unit table.** Its dimension is L²/t², so it
   converts with `C_u²` and is independent of `C_T`. `temperature` keeps dimension
   temperature and converts with `C_T`.
4. **Consequence: temperature becomes a free gauge.**
   - With θ explicit, changing `C_T` rescales T and `R_lat` inversely, and θ is
     unchanged. So the physics is invariant, as it already is for density, and
     D2's `eos_temperature_scale` is no longer _required_.
   - **Recommendation:** keep D2 as the _default_ gauge. At `R_lat = 1.0` the extra
     multiply is exact, so the finite-volume fixtures should not move. Verify this
     rather than assume it.
5. **Isothermal physics.** Set `T₀ = θ_L / R_lat` from the fluid's R, rather than
   `temperature = reference_temperature`. What gets recorded is decided in
   [isothermal_temperature_recorded_as_physical.md](isothermal_temperature_recorded_as_physical.md).
   With θ and T separated, that issue can record T₀ honestly under a physical unit
   system.

## 7. Open questions

1. **The name for θ in code.** Candidates are `variance`, `theta`,
   `kinetic_temperature` and `thermal_speed_squared`. The name should never be
   read as a temperature.
2. **Should θ be a recorded observable,** or only derived at use?
3. **Should D2 stay as the default gauge** once it is no longer required?
   Section 6.4 recommends yes, for baseline stability.
4. **Scope.** This could be done as one rename-and-reroute PR across LBM + DUGKS +
   finite-volume solver, or the lattice API could be changed first and call sites migrated per
   solver.
5. **Does any learned component** (learned closure equilibria, stability networks) need to
   consume θ rather than T for transfer across fluids?

## 8. Acceptance tests

1. **Weights moment.** For every velocity set with `_weight_calculator`, the second
   moment of `weights(θ)` equals θ over a range of θ inside the positivity window.
   Today this passes numerically; the test pins the contract.
2. **`R_lat ≠ 1` consistency.** Force a compressible run to `R_lat = 2`, for
   example by overriding the temperature scale. After one collision, the
   equilibrium's momentum-flux second moment must equal `p = ρ R_lat T` to
   roundoff. This fails today.
3. **Temperature gauge invariance.** A compressible rollout at `C_T` and at `4 C_T`
   with the same physical initial condition must agree to roundoff in every
   physical-frame observable. This is the June 2026 experiment in §4, which fails
   today.
4. **Regression.** With D2 kept as the default, `tests/solver/finite_volume/` remains
   bit-exact.

## Related

- [isothermal_temperature_recorded_as_physical.md](isothermal_temperature_recorded_as_physical.md):
  the recording side of the same conflation.
- [eos_temperature_scale_belongs_in_normalization.md](eos_temperature_scale_belongs_in_normalization.md):
  where the D2 temperature scale is assembled (`eos_temperature_scale`, `build_context`).
- [compressible.qmd](../../kinetic-theory/compressible.qmd), "Frames": the current
  `R_lat = 1` convention.
- [`test_stencil.py`](https://github.com/khegazy/neurde/blob/main/tests/calculators/test_stencil.py):
  the vorticity divisor bug, which came from mixing γRT with θ₀.
