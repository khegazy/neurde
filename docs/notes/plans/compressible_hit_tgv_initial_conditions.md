---
kind: plan
area: config
status: open
opened: 2026-11-04
---

# Generalize the HIT and TGV initial conditions to the compressible physics

**Status:** open, a proposal (2026-11-04). Nothing here is implemented. Related:
[hit_initializers_share_modes_not_transforms.md](../decisions/hit_initializers_share_modes_not_transforms.md),
[analytic_seed_as_a_physical_stress.md](analytic_seed_as_a_physical_stress.md)

The homogeneous isotropic turbulence (HIT) and Taylor-Green vortex (TGV) initializers run
only with the weakly compressible isothermal physics today. This issue records what ties
them to it and what a `compressible_fluids` version would need.

## The viscosity is not the obstacle

Every initializer and corrector receives the `TrialSolver`, so it can reach
`solver.physics`, `solver.physics.physics_parameters` and `solver.lattice`. Both correctors already
read the viscosity from `solver.physics.require_kinematic_viscosity_lattice()`, which the
physics derives from the Reynolds number. Nothing is hard-coded.

Both physics close the Reynolds number the same way:

| Quantity                     | Weakly compressible                                                          | Compressible                                                                                                                                                                                                                  |
| ---------------------------- | ---------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| nu from Re                   | `nu = Ma c_s N_x / Re` (`resolve_kinematic_viscosity`, L = `global_grid[0]`) | `nu = u_inf L / Re` (`_closed_freestream`, `neurde/physics/base/freestream.py`). L is `reference.length`, else an obstacle's size, else the domain length along the first axis (`neurde/physics/base/physics_parameters.py`). |
| How the initializer reads nu | `require_kinematic_viscosity_lattice()`                                      | Same method. It is set from `physics_parameters.kinematic_viscosity`, and is `None` (so the call raises) if the case states only a `dynamic_viscosity`.                                                                       |
| Velocity amplitude           | `freestream_speed(...)` = Ma c_s                                             | `velocity_init` = Ma sqrt(gamma R T_ref), or `reference.velocity`                                                                                                                                                             |

A periodic compressible case with no obstacle and no `reference.length` therefore already
uses the box-length convention the HIT and TGV cases use: Re = U N_x / nu, with
U = Ma sqrt(gamma R T).

## What ties the initializers to the isothermal physics

1. **Temperature.**
   - Both initializers call `constant_temperature(solver.physics, density)`
     (`neurde/physics/common/isothermal.py`).
   - It raises `TypeError` for a physics that does not pin a temperature, which the
     compressible physics does not.
2. **Equation of state and sound speed.**

   - The density is set as `rho = rho0 + delta_p / cs^2`, with
     `cs^2 = solver.lattice.reference_temperature`. This is the isothermal relation
     p = c_s^2 rho.
   - For an ideal gas started at a uniform temperature T0 it becomes

     ```text
     (1)  rho = (p0 + delta_p) / (R T0),   speed of sound c = sqrt(gamma R T0)
     ```

     The lattice reference temperature then stands for neither R T0 nor gamma R T0.

   - The Taylor-Green vortex Mach self-check, `max|u| / sqrt(cs^2) == Ma`, makes the same
     assumption. It would fail for gamma != 1 or T0 != theta_0, where theta_0 is the
     lattice reference temperature.

3. **The non-equilibrium correction.**
   - The compressible physics advects two populations: F (mass and momentum) and G (energy),
     with equilibria that depend on the local temperature
     (`neurde/physics/compressible_fluids/physics.py`).
   - The Skordos correction returns only `{"F": ...}`, built with
     Q_i = e_i e_i - c_s^2 delta at the lattice temperature.
   - A consistent compressible seed would also need a G correction, which carries the heat
     flux and depends on the Prandtl number, and an F correction re-derived at the local
     temperature.
   - The stress itself still applies: for a divergence-free initial field the bulk-viscosity
     and trace terms vanish, so Pi^neq = -2 rho nu S. Only the projection onto the
     populations changes.
4. **`stability_scale`.**
   - Both initializers set `stability_scale = 2` in their initial fields. It is declared by the LBM stability
     models (`neurde/solver/lbm/stability/base_stabilizer.py`).
   - A compressible LBM case with an entropic collision, such as
     `flow_around_objects/cylinder`, declares it.
   - A compressible case integrated with the finite-volume solver does not, and `make_fields` would refuse the
     initial fields.

## Proposed approach

These are suggestions. None of them has been implemented or tested.

1. **Temperature and density.** Set a uniform initial temperature T0 from `reference.temperature`, and take
   rho from equation (1).
   - Starting compressible TGV runs this way is, as far as I know, the usual benchmark
     setup. The exact formula has not been checked; verify it against DeBonis (2013, AIAA
     paper 2013-0382).
   - For compressible HIT, a uniform T0 with the pressure from the incompressible Poisson
     solve is one common low-Mach choice. Other initial-condition families exist (Samtaney,
     Pullin & Kosovic, 2001, _Phys. Fluids_ 13, 1415). Which to use is a choice to make.
2. **Sound speeds from the physics.**
   - Keep taking the amplitude from `freestream_speed`, which already works for both
     physics.
   - Replace `solver.lattice.reference_temperature` with the physics' own sound speeds where
     each is meant: R T0 in equation (1), gamma R T0 in the Mach check.
3. **Start compressible cases on the consistent initialization.**
   - Register no corrector at first, so the solver seeds the consistent start. The finite-volume solver
     refuses a corrector (`takes_population_corrector`).
   - A compressible analytic correction for F and G is a separate derivation and should be
     validated before use. [analytic_seed_as_a_physical_stress.md](analytic_seed_as_a_physical_stress.md) proposes that a
     corrector return a physical Pi^neq and that each solver map it onto its own
     populations. This would be the first real use of that design.
4. **Set `stability_scale` only when the run declares it**, instead of always.
5. **Test.**
   - `tests/experiments/test_analytic_seed.py` narrows the parameters to
     `WeaklyCompressibleFluidsPhysicsParameters`.
   - If compressible cases ever use an analytic seed, the test needs a physics-neutral nu
     and a check on the G moments.
   - For equilibrium-seeded compressible cases, extend the per-case initializer tests: a
     divergence-free field, the target kinetic energy, uniform T0, and rho from
     equation (1).

Steps 1, 2 and 4 are small: they replace isothermal calls with physics-dispatched ones.
Step 3's analytic correction is the real physics work, and it can be deferred by starting
compressible cases on the equilibrium.

## Apply the same review to the other initializers

HIT and TGV are not the only initializers written for the isothermal physics. Whoever takes
this on should run every initializer through the same four checks:

- a pinned temperature;
- the isothermal equation of state and the lattice sound speed;
- an F-only non-equilibrium seed;
- an unconditional `stability_scale`.

They should then generalize where a compressible version of the case makes sense, and
share the code, rather than fixing HIT and TGV alone. A search of `simulations/` and
`neurde/initialization/` (2026-11-04) finds:

- **`neurde/initialization/shear_layer.py`** (`paint_double_shear_layer`, used by the
  `kolmogorov` and `doubly_periodic` experiments).
  - Calls `constant_temperature`, always sets `stability_scale`, and sets a uniform
    reference density.
  - It is the closest analogue of HIT and TGV, and the same changes apply.
- **`simulations/poiseuille/initialize.py`** and **`simulations/acoustic/initialize.py`**.
  - Set the initial temperature to the uniform `solver.lattice.reference_temperature`.
  - That is right for an isothermal lattice. A compressible case would take T0 from the
    physics' reference state instead.
- **`simulations/shallow_water/initialize.py`** reads the lattice reference temperature. It
  belongs to a different physics, so check whether the use is a sound-speed assumption or
  the physics' own constant before changing it.
- **`simulations/testing/initialize.py`** calls `constant_temperature`. It is a test fixture,
  so changing it is optional.

Some initializers already handle a compressible gas and are the pattern to follow:

- `neurde/initialization/riemann.py` takes gamma and the gas constant from the physics and
  builds the temperature and energy from them.
- `neurde/initialization/vortex.py` (the isentropic vortex) reads `specific_heat_ratio` from
  the physics parameters.

The shared home for physics-aware initial-field code is `neurde/initialization/`, which already holds
the shear layer, the vortex, the Riemann problems and `canvas.reference_state`. A
physics-dispatched helper there would replace each initializer's isothermal calls at once.
Examples are "the uniform temperature and pressure-consistent density of this physics" and
"`stability_scale` if this run declares it".

## Open questions to check first

- Whether `domain_lengths[0]` in the compressible Reynolds closure is in cells or in
  physical units for a case that is not in lattice units.
- Whether the compressible physics' `kinematic_viscosity_lattice` is in lattice units for
  such a case: it is copied from `physics_parameters.kinematic_viscosity` unchanged.
- Whether D2Q9 and D3Q27 are accurate enough for the product-form equilibria at T0 !=
  theta_0, or whether these cases need a larger lattice. The comments on the compressible
  populations note closure errors away from the lattice temperature.
- The nearest existing example of a smooth periodic compressible initial condition is
  `simulations/isentropic_vortex/`. Its initializer shows the conventions for setting a
  temperature field.

## Confidence

- **From the code:**
  - The initializers receive the solver and read nu from the physics.
  - Both physics close Re with the first-axis domain length when nothing else is given.
  - `constant_temperature` raises for the compressible physics.
  - The compressible physics has the F and G populations.
  - `stability_scale` comes from the LBM stability models.
- **Reasoning, not checked:**
  - Equation (1) as the right compressible initial condition.
  - That the F correction needs re-deriving at the local temperature.
  - The form of the G correction.
