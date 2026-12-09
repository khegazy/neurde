---
kind: plan
area: dugks
status: open
opened: 2026-09-22
---

# What the DUGKS solver does not share yet

**Status:** open, but narrower than it was. `FiniteVolumeSolver` is a `TrialSolver` behind the
shared host, and a physics that declares a `finite_volume` population model steps through the real
solver: `compressible_fluids` (two populations), `weakly_compressible_isothermal_fluids` (one;
`testing/finite_volume_weakly_compressible_2d`, [`weakly-compressible.qmd`](../../kinetic-theory/weakly-compressible.qmd)),
`shallow_water` (one, a height) and `compressible_mhd` (five). This file lists what is
still private to it. None of it is a correctness bug.

## What the DUGKS and the LBM now share

The physics declares the populations, their moments and their closed-form equilibrium
components per population kind (`PopulationModel`, [`physics.qmd`](../../kinetic-theory/physics.qmd)),
and both solvers build those components with `TrialSolver.setup_equilibriums`. Both read
the physics' closure (`get_observables`) for their observables, take their initial state from
`TrialSolver.prepare_initial_state` ([`normalization.qmd`](../../utils/normalization.qmd),
"Initialization policy"), and relax by the physics (`BasePhysics.relaxation_time` for the
finite-volume step, `relaxations` / `after_collision` for the LBM collision). The thermodynamic
constants (`Cv`, `gamma`) are read from the physics' context at the call, not copied.

## What is still open

| Item                                                                                                                                                               | Where it is tracked                                                                               |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------- |
| The face-flux and reframe code names the mass and energy populations by role (`f`, `g`)                                                                            | [`dugks_fg_population_contract.md`](dugks_fg_population_contract.md)                              |
| DUGKS populations are declared dimensionless and unrecorded (`passthrough`), not derived from the physics as the LBM's are; physical-unit runs work and are tested | [`dugks_finite_volume_population_units.md`](../decisions/dugks_finite_volume_population_units.md) |
| A finite-volume face cannot be driven                                                                                                                              | [`driving_a_finite_volume_face.md`](../decisions/driving_a_finite_volume_face.md)                 |
| A decomposed run is refused                                                                                                                                        | [`dugks_domain_decomposition.md`](../decisions/dugks_domain_decomposition.md)                     |

Without an issue of their own:

- **Compressible-only pieces.** The energy source acts on the ideal gas (a model with no energy
  population refuses one, `Kinetics.population_sources`), and `finite_volume_from_primitives` converts a
  pressure to a temperature with `R_specific`. The momentum force takes both gauges
  (`neurde/solver/finite_volume/forcing/sources/momentum.py`), and the continuum IBM bodies run on weakly
  compressible and shallow water as well as on the gas
  (`tests/solver/finite_volume/test_continuum_ibm_physics.py`). The semi-Lagrangian transport
  ([`semi_lagrangian_finite_volume.md`](semi_lagrangian_finite_volume.md)) takes the fixed gauge too, with staged sources at
  `force_centering: explicit` only.
- **Closed-form equilibria only.** A DUGKS population accepts the closed-form closure its model
  declares (`grad`, `polynomial`, the linear `flux_*` closures of `compressible_mhd`) with its options set from `case.simulate_equilibrium_closure`; the
  iterative and learned ones keep warm-start regions the face pass has no notion of.
- **One relaxation time on the carrier.** The physics' statement is shared
  (`BasePhysics.relaxation_times`, the viscous time $t$), and so is what a run records of it:
  `relaxation_time_<population>` and, for a gas, `thermal_relaxation_time`, a time converted
  between unit systems, written at collide on both solvers after the flow's closures and
  floors (the LBM's turbulence term and boundary floor; the finite-volume step's closures, vacuum
  cap and floor) and before any numerical stabilizer. The lattice's stability model acts on the mass
  population alone, and `stability_scale` and `momentum_time_scale` (what the collision
  applied, $t + 1/2$ stabilized) stay recorded beside it. The lattice's `time_scale` and
  `tau_thermal`, and the finite-volume step's `tau`, are working variables and no longer
  recorded. Neither solver has the other's modifiers; each records what it applied of its
  own.
- **The finite-volume collision relaxes by BGK, and a Grad closure needs no other.** The BGK
  trapezoid's algebra is one statement (the collide, the bar-plus, the face recovery and the
  sources are pairs of coefficients of one step rate, `neurde/solver/finite_volume/collision/relaxation.py`;
  `step_rate`, `source_weight` and `source_share` in `neurde/units/relaxation.py`), the LBM
  collisions read the same rate (MRT, KBC, the entropic collision, the Guo-type source
  prefactors and the Prandtl correction), `ModalRelaxation` (`neurde/solver/lbm/collisions/modal.py`)
  is the operator of the LBM's MRT, and a collision is given the lattice of each population
  by label. MRT and the regularized collisions were tried on the finite-volume step, with the
  hydrodynamic modes of each population taken from its Grad contract (total order 3 for `f`, 2
  for `g`, order 3 along each axis for `h`, on the velocity set of the contract) and the
  operator's correction added to the collide, the bar-plus and the face recovery. They change
  nothing. At the cells the correction is 1e-16 of the departure from equilibrium, because
  every frame hop is a Grad transform, which keeps the moments of the contract and leaves the
  ghost modes empty; at the faces it is large (3% of the departure for `f`, 29% for `g` on a
  Sod tube) and still changes a rollout by 1e-14, because the face populations go back
  through Grad transforms into the cells' frames. Ghost rates of 1 and 0.5, the
  regularized and the recursive regularized preset, Sod and the stiff `finite_volume_raw_sod`: all
  1e-14. The damping a regularized lattice collision adds is what the Grad closure already
  does, so a finite-volume run refuses a collision other than BGK where it is composed, with this
  reason; it used to run a case that stated one as if it had not. What is not tried: a
  hydrodynamic order below the contract's (which would damp the heat flux of `f`, a physical
  mode at its own time), and a rate for the trace of the stress (a bulk viscosity), which is
  the one thing a modal operator would add that a Grad closure does not. `HeatFlux` stays as
  it is: as a mode of the operator it would be the same arithmetic.
- **Subgrid closures and shock viscosity on the finite-volume step.** Both add a viscous
  time to the physics', $t_\text{eff} = t + \nu_t/\theta + \mu^*/p$, and what they read is the
  observables of the cells, so they are shared: `neurde/subgrid` states each model with
  the cell spacings and the step explicit (a derivative is over the spacings; the eddy viscosity
  $(C\Delta)^2 D(\nabla u)$ takes the filter width $\Delta$, the side of the cube of the cell's
  volume; the pressure sensor's coefficient is a diffusion number per step, so its viscosity is
  $\rho\, s_c\, \Delta x^2/\Delta t$ of the sensor; the Ducros coefficient takes $\Delta x^{r+2}$).
  The lattice calls them with a cell of 1 and a step of 1 and rolls out bit-identical to before
  (ten cases); `neurde/solver/finite_volume/subgrid/added.py` (`AddedViscosity`) calls them with the grid's.
  The cells' time is kept as `added_time`; the face recovery relaxes at the mean of its two
  cells', as it does for every other field of the bar-plus. Taken: the gradient closures (WALE,
  Vreman, sigma, the dynamic gradient Smagorinsky) on a periodic domain without obstacles and on a
  single isothermal population (the filtered equations of Malaspinas & Sagaut 2012, Sec. 5.2);
  the pressure and Ducros shock viscosities on a physics with an absolute pressure (a gas).
  The same flow on cells a tenth the size, the viscosity a tenth, takes the same steps and
  gives the same fields to roundoff (1e-15) with every one of them, on both transports; a
  constant added time and a viscosity raised by it are one run. Refused at composition: the
  Smagorinsky closure (it reads the strain from the non-equilibrium stress of lattice
  populations, which the finite-volume step has not) and a stability model that corrects the
  lattice's relaxation from its populations (entropic scale, KBC, learned). Not done: a gradient
  closure on a gas (the added time would have to be split between $f$ and $g$, with a turbulent
  Prandtl number), at a wall or an immersed obstacle (the gradient is the periodic central
  difference), and the dynamic closure's test filter across a domain decomposition.
- **The Prandtl number through the faces** (fixed). The cell's bar-plus relaxes the heat flux
  at $\tau_2 = \tau/\mathrm{Pr}$, and the face recovery (`raw_from_bar` via
  `recover_raw_average_frame`) used to invert it at $\tau_1$. Kallikounis & Karlin (2024,
  Eqs. 110 and 92-93) put the quasi-equilibrium relaxation at the cell centres only (Strang), so
  the paper's face pass is at $\tau_1$ throughout; the fused trapezoid here is not that physics,
  and its inverse at the face has to match it. Measured on the decay of the entropy mode (an
  isobaric temperature wave, read as $\ln T - (\gamma - 1)\ln\rho$, 32 cells, MUSCL,
  $\mu = 3\cdot10^{-3}$, rate over steps 167 to 500 against the shear wave's): the effective
  Prandtl number was 8.8% off at $\mathrm{Pr} = 0.71$ and 15.3% off at 0.5; with the recovery at
  $\tau_2$ for the heat part it is 0.13% and 0.2% off, the same at 32, 64 and 128 cells and at
  CFL 0.4, 0.2 and 0.1, and -0.02% at $\mu = 10^{-3}$ ($\mathrm{Pr} = 0.5$). What is left goes
  with $\tau$, not with the grid or the step, as a finite-$\tau$ kinetic correction
  $(k c \tau_2)^2 \approx 0.2\%$ would; at $\mathrm{Pr} = 1$ the entropy rate equals the shear
  rate to 0.06%. `tests/solver/finite_volume/transport/dugks/face_pass/test_finalize.py` pins the algebra.
  Measure it on the entropy, not on $T$: an isobaric seed excites a weak acoustic wave that
  leaks into the amplitude of $T$ (a $T$-based rate read $+1.7\%$, $-0.6\%$, $-1.6\%$ and
  $-2\%$ over $\mu$ and $\gamma$ at $\mathrm{Pr} = 1$, where the entropy rate is exact), and
  fit the rate between two times, since a single-time fit carries the start-up offset.
- **Rollout entry.** The DUGKS rollout (`FiniteVolumeRollout`) normalizes the carrier before it enters
  the solver's units and starts its clock inside its two bounded obstacles; the LBM rollout
  (`LbmRollout`) moves the context first and starts the clock at the entry of its body. Runtime
  control is shared (the accepted-step loop starts it on both); the conservation monitor is the
  LBM rollout's only.
- **Forcing and boundary conditions** are two stacks over shared laws (`common/forcing`), and
  population classes (LBM) against macro ghost states (DUGKS). The immersed boundary
  (`common/ibm/manager.py`, small per-family subclasses) is the pattern to copy.
