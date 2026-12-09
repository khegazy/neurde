---
kind: plan
area: shallow_water
status: open
opened: 2026-10-05
---

# Shifted-equilibrium shallow water: what is not done

**Status:** open. Sections 1 to 7 below are what the implemented model leaves.

The model is Hosseini & Karlin, _Phys. Fluids_ 37, 102114 (2025),
[doi:10.1063/5.0295340](https://doi.org/10.1063/5.0295340) ([Hosseini2025]); the
implemented part is described in
[shallow.qmd](../../kinetic-theory/shallow.qmd) ("Model"). Equation numbers below are the
paper's. Evidence for the measurements is the scan scripts' output summarized in
"The stability envelope" there.

## 1. Boundaries, obstacles and domain decomposition

Obstacles are done for the slice described in
[shallow.qmd](../../kinetic-theory/shallow.qmd) ("Walls"): stationary `solid_wall` obstacles,
halfway geometry and reconstruction, active interior, no-slip or `free_slip`, in a grid that
stays periodic. The derivatives read the mirror image of the fluid across a wall
(`WallMirror`), the carrier holds the masks from the start, and the solid wall reads the
mass observable the physics names rather than `density`. What is still refused, each with its
reason:

- **Open faces beyond the Riemann outflow.** Domain faces are done for the `Inlet`, the
  prescribed-depth `PressureOutlet`, the `ConvectiveOutflow` and the `RiemannOutflow` (the
  stencil repeats the face cell past an open face; [shallow.qmd](../../kinetic-theory/shallow.qmd),
  "Open faces"): exact for steady subcritical flow, and the Riemann face carries a pulse out
  at 2 to 7 % reflection along the normal (the convective face at the wave speed, 11 %),
  stable at every amplitude, viscosity, flow and pressure split measured. Left:
  - _Grazing incidence._ At 63 degrees to the face normal the Riemann face reflects 20 %
    (the convective face 14 %). The transverse terms of the invariant's equation moved it
    from 19.9 % to 19.7 % in a scratch patch, so they are not the cause; what remains is
    the face's own imperfection (its observables are advected one cell and its populations reset
    to the equilibrium of the observables, not to what the characteristics deliver). Applying the
    exterior state to the unknown populations directly, as the gas `characteristic_outflow`
    does, is the untried route.
  - _Other physics._ Done for the weakly compressible isothermal and acoustic physics
    (`docs/lattice-boltzmann/domain-boundaries.qmd`, "Riemann outflow"); the acoustic one is
    refused in a medium (one rest density and sound speed), the other physics raise at the
    face's first step, not at build. A gas keeps its own `characteristic_outflow`.
  - The `speed: local` default of the convective face is the flow's and not the wave's (it
    reflects as a zero-gradient face does); a shallow-water case that wants a convective
    face states `speed: fixed`, and prefers the Riemann one.
  - Open boundaries on rotating flow (geostrophic adjustment) are a harder problem and out of
    scope; so are supercritical faces (two conditions at an inlet, none at an outlet),
    untested at $\mathrm{Fr} \ge 1$.
- **Domain decomposition**: `exchange_halo` and `dd_plus_shift_indices` as the calculators use
  them, one halo layer for the force and the bed, two for $\Phi$'s five-point
  `axis_derivative`; the wall mirror needs the solid mask halo-exchanged too.
- **Moving obstacles**: the mirror's masks and the free-slip pairs are built for an obstacle that
  stands still.
- **`link_bounce_back` thin walls**: no solid cells, so no mirror image; a one-cell obstacle does it.
- **`fixed_equilibrium` volumes and interiors**: they hold a state of their own (a depth and a
  velocity), which the mirror does not read.
- **`bouzidi` and `grad` walls**: the wall is not halfway, so the mirror plane is elsewhere.
- **3D**: the free-slip pairs are D2Q9.
- **A curved free-slip wall**: a staircase is mirrored only where the cells define a normal,
  about half of its diagonal links; the rest bounce back. An inviscid curved wall needs a
  normal-aware treatment (a distance-based reflection), which is research, not plumbing.
- **Wet/dry at a wall** and **the bed at a wall** (the bed is mirrored evenly, so its normal
  slope vanishes at the wall; a bed that meets a wall obliquely is untested).

## 2. Case B and the flow speed

`pressure_split: hydrostatic` is limited in the flow speed to $\min(gh/2,\,\tau-\tfrac12,\,0.1)$
cells per step (Case A to 0.2, exact boundary 0.25 to 0.3): at $c=0.2$ a flow of 0.03. This is
inherent to $P_0=P$ at slow wave speeds, not a defect of the discretization: the equilibrium
temperature $gh/2$ is far below $\theta_0$. A reference pressure between the two
($P_0/h=\max(gh/2,\theta_0)$) was considered and not pursued: it is Case A wherever
$c<0.82$, and above that it inherits Case B's celerity limit, which is below Case A's.
Case B keeps one advantage, an accurate phase speed (0.15 % at 32 cells per wavelength
where Case A's force stencil is 3 to 15 % fast at $c=0.2$); use Case A for slow waves,
which is the default.

## 3. The limits are measured, at the points measured

`max_stable_celerity` and `max_stable_speed` come from the exact linearized step on a
$24\times24$ box at $\tau$ of 0.505 to 0.95, and 400-step noise runs on $32\times32$.
Not covered: other grid sizes, a non-uniform base state (a dam break near a limit),
$\tau>1$, and the combination of both limits near their corners. A stability test that
builds the Jacobian of the physics' own step, rather than a replica, would replace the
probe; the physics has no step on populations to differentiate yet.

## 4. External forcing and the bed

`physics.forcing_term` still goes through the solver's Guo source and half-force
velocity, additively with the model's own force. The paper folds $F_\mathrm{ext}$ into
$\xi^*$ (Eqs. 5, 25); the two differ by an $O(F_P F_\mathrm{ext})$ cross term in the second
moment. Forced runs over a bed are not validated. Coriolis ($\boldsymbol F_c$, Eq. 10) is
wired (`ShallowWater.coriolis_force` in `neurde/physics/shallow_water/physics.py`, the half step
of the velocity taken implicitly; [shallow.qmd](../../kinetic-theory/shallow.qmd), "Rotation
(`coriolis`)"). Wind and bed shear (Eqs. 7-9) are not wired.

## 5. Wet/dry fronts

$h\to0$: $\boldsymbol F/h$ and $\Phi/h$ divide by the depth (clamped at `Numeric.floor`).
No positivity-preserving treatment.

## 6. The learned `swe` closure

`simulate_equilibrium_closure.F: physics_type: swe` is the new numeric equilibrium. A learned closure
closure trained on Zhou's equilibrium targets would need retraining; none is shipped.
`neurde/data/synthetic` regenerates targets from the analytic
form.

## 7. Identity

Nothing in the composed config changed for a Case A case, so `identity_key` and the dataset
directory of a shallow-water case are the same before and after the model changed; a
rollout generated with Zhou's equilibrium would be found and reused. A case that sets
`pressure_split` or `bulk_viscosity_ratio` hashes differently.
