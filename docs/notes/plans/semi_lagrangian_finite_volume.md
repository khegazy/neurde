---
kind: plan
area: finite_volume
status: partial
opened: 2026-07-20
---

# Semi-Lagrangian finite-volume transport

**Status:** partial. The transport is built (#284): `solver.transport.type: semi_lagrangian` selects
`SemiLagrangianTransport` (`neurde/solver/finite_volume/transport/semi_lagrangian.py`) in place of the
DUGKS face pass; both sit behind `FiniteVolumeSolver`. What crosses each face in a step is the
flux-form read of `neurde/solver/finite_volume/transport/flux_read.py` (`FluxRead`), with periodic, open, reflective and fixed-state faces
([realizability_edges.md](realizability_edges.md)), stationary no-slip walls of staircase
obstacles ([Walls](#walls)) and staged sources (`force_centering: explicit` only). Refused:
continuum IBM obstacles (their correctors are the face-flux scheme's), force centerings other than
`explicit`, free-slip and moving walls, and domain decomposition (refused for every finite-volume
transport). Not built: moving geometry. What remains
is listed under [Open](#open).

## Transport contract (decided): semi-Lagrangian

The solver follows each population along its velocity over the
step, `x - v_i δt` to `x` (the semi-Lagrangian realisation of PRE 106 Sec. III A). It integrates the
reconstruction of the donor cell over the interval the nodes that move toward each face sweep
(`FluxRead`), instead of reading the populations at the
departure points: the read at the departure points does not conserve where the nodes of
neighbouring cells differ, which is why the transport is the flux form.
The solver is a semi-Lagrangian finite-volume solver, not an exact
collide/stream LBM.

Shared with the face-flux transport: `Kinetics`, the realizability limiter
(`neurde/solver/finite_volume/transport/realizability.py`), the reconstructions of
`neurde/solver/finite_volume/reconstruction/`, and the collision
(`FiniteVolumeCollision.collide_populations`). Do not extend `StandardStream`: its gather tables are
built once from the integer `links`, and `interpolate_lattice_shift` is
not a moment-preserving frame transform.

## What the papers do

| Paper                                                                                                       | Kernel                                                                                  | Frame                                                                              | Notes                                                                                                                                                                                                                                                                      |
| ----------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| PRE 106, Sec. III A (2022)                                                                                  | 4-point B-spline with limiters                                                          | predictor-corrector at the departure point                                         | Strong shock tube (T ratio 1e5): SL almost identical to FV, slightly larger oscillations. Leblanc: density under-predicted, shock misplaced; the paper attributes it to the conservation error at low density (Sec. IV B 6).                                               |
| Reyhanian, PhD thesis, ETH Zurich (2021), doi:10.3929/ethz-b-000522586                                      | third-order Lagrange by default; WENO-type, K3 and K3-TVD in Ch. 4                      | predictor-corrector until the gauge converges (Fig. 6.1)                           | The source of the papers above, plus Ch. 8, a budget-rescaling conservative physics (every weight of a source cell divided by the mass it hands out, after Lentine, Grétarsson & Fedkiw, JCP 230, 2857 (2011)), tested on a periodic Kelvin-Helmholtz instability on D2Q9. |
| Reyhanian, Dorschner & Karlin, arXiv:2002.09217 (2020; PRE 102, 020103(R) under another title, unconfirmed) | tensor-product cubic Lagrange (4x4 taps at the departure point), App. D                 | the gauge is `(u, p/ρ)` for a general equation of state; no iteration is described | Real-gas (van der Waals) multiphase finite-volume solver on D2Q9: speed of sound, saturation densities, anomalous shock tube, shock-droplet interaction at Ms 1.18 to 1.47. No conservation discussion.                                                                                    |
| Reyhanian, Dorschner & Karlin, Comput. Fluids 263, 105947 (2023)                                            | K3 (see below) with a TVD limiter ("K3-TVD"), or a WENO-type 4-point interpolation (W4) | predictor-corrector until the frame follows the flow                                   | Sod, Lax, Shu-Osher, strong shock tube, Leblanc (Nx = 4000, t = 6, γ = 5/3), double Mach reflection (1201x301), Mach-30 jet, all on **D2Q9**; CFL 0.2 on max\|v_i\|. K3-TVD runs all of them; W4 fails Leblanc and the jet (negative p, T).                                |
| PRE 110, 045313 (2024), Eq. 35                                                                              | 3-point (second-order) Lagrange                                                         | the local observables; the flowchart (Fig. 1) has no iteration                          | Each stencil node is transformed from its own frame into the target frame before interpolating. Tests: sound speed, dissipation, thermal Couette, Mach-80 jet 2000x1000. No shock tube, no conservation measurement, no FV comparison.                                     |
| Bhadauria & Karlin, Comput. Fluids 271, 106152 (2024)                                                       | second-order Lagrange with the K3-TVD limiter of Reyhanian et al. (as stated)           | interpolated from the neighbouring nodes, "no iteration"                           | Compressible cases (Schardin, cylinder at M 1 to 5, channel at M 3, 1280x640) run at CFL 0.1; only the low-speed cylinder uses 0.9.                                                                                                                                        |

The later papers are not predictor-corrector, but none says where the frame is
interpolated (at the node or at the departure point) or in which frame the equilibrium is
evaluated. The flux read interpolates no frame: the frame of a face is the mean of the
velocities and temperatures of its two cells (`flux_read.py`). The papers' own compressible
runs use CFL 0.1, so the long-step advantage of semi-Lagrangian transport is not what they
exploit.

Walls and open faces (Bhadauria & Karlin): the departure stencil depends on the local
velocity and temperature, so which populations are missing cannot be known beforehand. Every
node with an incomplete stencil is marked a boundary node and ALL its populations are
replaced by a non-equilibrium extrapolation, `f = f^eq(ρ_bnd, u_bnd, T_bnd) + f^(1)`: the
observables by Dirichlet/Neumann interpolation along the wall normal from two reference points,
the non-equilibrium part by the same from inverse-distance (8-node) reference stencils,
the stencil populations transformed into the boundary node's frame first. Second order
(Blasius), not conservative. The transport takes the ghost cells of
`DomainEdges` and `GhostWalls` instead ([Walls](#walls)).

Shock capturing (Reyhanian et al.), which the later papers reuse:

- **Kernel K3.** A 4-point kernel, `1 - 5/2 u² + 3/2 u³` on `[0, 1]` and `(2-u)²(1-u)/2` on `[1, 2]`
  (Monaghan's Richardson-improved B-spline). It is the Catmull-Rom cubic-convolution
  kernel (checked numerically): interpolating, C1, third-order, reproduces polynomials
  through degree 2, so its weights sum to 1 and it has negative lobes. The flux read takes
  its parabola as the `parabolic3` reconstruction (the parabola through three cells,
  `neurde/solver/finite_volume/reconstruction/schemes.py`; `flux_read.py` gives the flux it
  integrates).
- **Limiter.** A Sweby-type flux limiter on that stencil (`limiter: k3_tvd`, `k3_phi` in `flux_read.py`), `Φ(r) = max[0, min(8r, 1, 2/(r-1))]`,
  derived for a constant Courant number with `|σ| < 1`, so it has no meaning for a
  departure point more than a cell away. The slope ratio `r` comes from a MACRO field,
  the zeroth moment of each population set (ρ for `f`, total energy for `g`; temperature
  in the double Mach reflection and the jet), so one limiter value serves every node of a
  cell's population set.
- **2-D.** Direction by direction: interpolate along one axis, then the result along the
  other.
- **Mass.** Measured only as an inset (total mass against time) of the strong shock
  tube: K3-TVD conserves it well and W4 does not, and the paper ties W4's misplaced shock
  to that loss. K3 is described as conserving mass better than L4 and W4 "in our
  experiments"; no numbers in the text. The conservative physics is in Reyhanian's thesis
  (Ch. 8, above).
- **Lattice.** D2Q9 throughout, which cannot carry the full order-3 `f` contract (see
  the transport contract), so these results say a reduced contract is workable in 1-D and the 2-D cases
  listed. The 2023 paper does not state the moment set. The same first author's 2020
  paper (App. C, Eqs. 46 to 51) does for D2Q9: the nine tensor moments `M_mn` with
  `m, n <= 2` (which includes `M22` and leaves out `M30`, `M03`, the only full-rank
  choice on a 3x3 tensor lattice), and an explicit dimension-split transfer,
  `f'_kl = w(k) w(l) Σ_ij g_x(i,k) g_y(j,l) f_ij`, a dot product with no linear solve.
  The 2023 contract is presumably the same; not confirmed.

## Walls

Stationary no-slip walls, adiabatic or isothermal, with the halfway or the Grad
reconstruction (`obstacles:` entries with `enforcement: link_wall`, the same ones the face-flux
transport takes; `neurde/solver/finite_volume/boundaries/walls.py`, `GhostWalls.ghost_moments`). The ghost's populations are rebuilt from its raw moments
(`GhostWalls.reflected_moments`). The measurements below were taken on the read at the
departure points the transport had before the flux read, with these ghost cells; they were
not repeated on the flux read except where stated.

**Design (not in any paper).** The read takes the raw moments of the cells around a face
(`FluxRead.reach` of them on each side), and a cell is moved into a frame from its raw
moments alone. A solid cell the read reaches therefore only needs the raw moments of a ghost
cell. Each such cell (`mirror_sources`: every solid cell within that radius of the fluid, a
static map) takes
the reflection of one fluid cell: the one the nearest wall face puts at its mirror distance
(a cell `d` from the fluid reflects the cell `2d - 1` past the face, along the axis it is
nearest to the fluid on; the nearest fluid cell in the box of the radius when it has none on an
axis, as the cell diagonal to a corner; the cell `d` away when the mirror is itself solid).
The reflection is the face-flux transport's ghost state
(`GhostWalls.ghost_state`: velocity reversed, the wall's temperature at the face, the
Grad reconstruction of its populations, the retempering of an isothermal ghost), moved into
the ghost's own frame, and its moments are written over the rest state the solid cell holds.
The reconstruction the read integrates does not change. The limiter reads a solid
neighbour of a fluid cell as the reflection of the cell's own observables
(`GhostWalls.ghost_neighbours`), and the mass flux of a face between the gas and a solid
cell is removed (`GhostWalls.wall_faces`, `WallFaces.stop_mass_flux`).

**Measured (CPU, fp64, 64 x 32 box, Lagrange cubic read):** a gas at rest beside a staircase
cylinder stays at rest to 3e-15 (adiabatic and isothermal at the gas's temperature); a no-slip
channel decays `sin(pi y / H)` at 1.003 of `nu (pi / H)^2` and keeps its mass to 1e-12
(a flat wall's reflection is exact); the isothermal channel relaxes its temperature mode at
0.92 of the closed-cavity rate (the face-flux wall: within 8 % at the same viscosity).

**What it does not do.**

- **The read at the departure points was not exactly impermeable at a staircase** (the flux
  read removes the mass flux of every wall face and keeps the mass of a box with a staircase
  cylinder to roundoff, `tests/solver/finite_volume/test_semi_lagrangian_walls.py`). A Mach 0.34 flow past the staircase
  cylinder loses 1.2e-4 of its mass in 120 steps with an adiabatic wall (the face-flux wall:
  4e-15) and 2.5e-4 to 6.3e-4 with an isothermal one (wall at the gas's temperature, and 1.2
  times it). A flat wall is far better: the closed isothermal channel, started 5 % hot, drifts
  by -7.5e-5 in 400 steps, and the ghost density exponent that zeroes it is 1.06 against the 1
  of `rho sqrt(T / T_ghost)` (the density that keeps a wall impermeable to a gas at rest). In a
  flow that exponent is not a constant: the cylinder's drift is zero at 0.5 for a wall at the
  gas's temperature and near 1.3 for a wall at 1.2 times it. The at-rest formula is exact for a
  Maxwellian and approximate for the half-range flux of the gas that arrives; a balance of the
  actual flux, as the LBM Grad wall does per region, would remove the dependence and has not
  been tried. The two ghost cells a diagonal reads at a corner are not mirror images of each other
  either, which is the adiabatic 1.2e-4.
- **The isothermal ghost's temperature was unbounded, and it is what stopped a supersonic
  cylinder (fixed: above the wall the ghost is `T_wall^2 / T`, the hybrid below).** The ghost is the image `T_ghost = 2 T_wall - T` (the wall's temperature at the face
  when the profile is linear) with the density `rho sqrt(T / T_ghost)` that keeps a wall
  impermeable to a gas at rest. Where the gas is hotter than twice the wall (the stagnation
  region of the Mach 1.2 to 1.8 cylinder, `T` up to about 2 against `T_wall` 1) the image reaches
  zero and the density factor diverges: the isothermal SL cylinder (K3-TVD, GPU, 500 x 300,
  `flow_around_objects/cylinder_sl`) stops at step 20 (Mach 1.2) and 125 (Mach 1.8). The cold
  side is not the problem (`T_ghost` is at most `2 T_wall`). Bounding the image from below
  is enough, at Mach 1.8 for 800 steps: a floor of 0.05, 0.1, 0.2, 0.667 `T_wall` and symmetric
  clamps of 1.25 to 3 all complete (0 to 4 rejects); a cap above alone (1.5, 1.7) does not (stops
  at step 113). So does `T_ghost = T_wall` (2 rejects), and a smooth parameter-free hybrid
  (the image below `T_wall`, `T_wall^2 / T` above it, joined with the same value and slope at
  `T = T_wall`, positive everywhere: 0 rejects at Mach 1.2, 3 at 1.8). The geometric image
  `T_wall^2 / T` on both sides is not usable (a cold cell makes a ghost 200 times hotter, 26 and
  43 rejects, `T` to 1.5e4). Accuracy where the profile is resolved does not depend on the
  bound (closed isothermal channel, temperature mode 0.507 and 0.667 at amplitudes 0.05 and
  0.4 for the image, every clamp and the hybrid; the face-flux wall 0.566 and 0.738; `T_ghost =
T_wall`: 0.456 and 0.605).
  Over 3000 steps at Mach 1.8 (about 3.4 diameters; the horizon is 24) the floor at 0.2 `T_wall`,
  the hybrid and an adiabatic wall all finish (3, 9 and 6 rejects) with a wake that is
  nowhere clean: the density falls to 1e-3, cells reach `T` of 100 to 600, and the floor run has
  a burst of reverse flow in the wake (`u_x` to -13 between steps 1250 and 2000, gone by step 2250);
  the adiabatic wall is the quietest (`u_x` no lower than -1.4) and the hybrid has the most hot
  cells.
  The hybrid run to 20000 steps (`t` = 363 of 450, 19 diameters of travel; it stopped on the
  step cap) had 9 rejects, none after step 1872. The first 4000 steps (to `t` = 23) are rough
  (`T` to 64, density to 5e-4); from step 5000 on the field is smooth and steady: density 0.16 to
  5.1, `T` 0.75 to 1.9 (the maximum of 1.65 is the total temperature of the freestream),
  reverse flow in the wake no lower than `u_x` = -0.11 (0.05 of the freestream). The fluid
  mass of the open domain moves by +0.15 % then -3.8 % and back as the bow shock settles
  (inflow and outflow are open: it is not a leak measure).
- **The CFL number of the cylinder case.** `flow_around_objects/cylinder_sl` (then
  `cylinder_finite_volume`) was written with `cfl: 0.1`, copied from `ibm/cylinder_finite_volume` (where it was chosen for the immersed-boundary
  rim), and 0.1 is what makes the SL run slow: the step is `cfl dx / max|v_i|` over the nodes
  of the hottest cell's frame (about 5 against a flow speed of 2.13 once settled, so 0.04 cells a
  step against the LBM's 0.95). Mach 1.8, hybrid ghost, K3-TVD, GPU, to `t` = 40 (2 diameters of
  travel): CFL 0.9 stops at step 16; 0.5 completes in 397 steps (97 s, 1 reject); 0.2
  in 1166 (297 s, 3 rejects); 0.1 in 5158 (1333 s, 9 rejects). Against the 0.1 run at
  `t` of 37.7 the fields differ by 0.6 % (0.5) and 0.4 % (0.2) in density over the fluid, 2 to
  5 % near the obstacle and 4 to 8 % in the wake (the runs are at `t` 40, 37.2 and 37.7 and the
  wake is unsteady, so the wake figures include a time offset); the shock stands 16 cells ahead
  in all three, the stagnation density is 4.71, 4.78 and 4.80, the wake's reverse flow
  -0.157, -0.144 and -0.162. Not tested: convergence (0.2 and 0.1 differ from each other as
  much as 0.5 does), a time average of the wake, and the DUGKS transport at a larger CFL.
  There is no maximum stable CFL to derive for this start. The 400-step outcome from the
  impulsive start is clean for 0.1 to 0.5 (0.2, 0.3, 0.4, 0.45 and 0.5 take 0 to 4 rejects) and
  erratic above it: 0.55 completes with 36 rejects, 0.6 stops at step 27, 0.65 completes (6
  rejects), 0.7 stops at step 15, 0.8 completes (3 rejects), 0.9 stops at step 16. The failure
  at 0.9 persists as the policy lowers the CFL (21 rejects at the same state), so the early
  accepted steps are what is damaged, not the step that fails. The classical positivity bound of
  an unsplit update, the sum over axes of `|v_ia| dt / dx_a` at most one (a CFL of about 0.63 on
  this code's per-axis definition for a flow along `x`; 1/3 in 3-D), sits just above where
  the reliable range ends but does not predict the outcomes above it (0.6 fails inside it, 0.65
  and 0.8 pass outside), so `compute_dt` does not use it. Not tested: whether the developed flow
  (past `t` of about 25) takes a larger CFL than the start does, which needs a run resumed with
  another CFL (a checkpoint is written only on a stop signal, and restores the adapted CFL;
  not re-checked). Per step the read at the departure points cost 0.26 s on the 500 x 300
  grid against the LBM's 0.040 s (compile off, fp64); the flux read runs `cylinder_sl` at
  CFL 0.5 for 1500 steps in 50 to 55 s, 0.03 to 0.04 s a step
  ([realizability_edges.md](realizability_edges.md)).
- **The Mach 1.8 cylinder dies of its impulsive start, in both finite-volume transports.** The face-flux
  case (`cylinder_dugks`) stops non-finite at step 50. The step observer puts the first bad
  trial at (187, 150), the first fluid cell behind the rear pole of the staircase circle (a
  one-cell protrusion), with six unbridged faces and an energy-population flux into it of
  about 56 against a mass flux of 0.34. With the four pole cells removed it runs to step 143
  and fails at (185, 158), a rear-flank staircase corner, where the cell before the failure is
  at `T` = 0.002 and density 0.09. A convex staircase corner is a Prandtl-Meyer turn of up to
  90 degrees (the maximum at this Mach number is about 110), the start has no boundary layer
  to slow the wall cells, and `mu / p` in those cells (about 5) is longer than the time that
  has passed (3), so conduction does nothing: a frame at `T` near zero is where the Grad
  frame transform is singular. Evidence that it is the start: the gas initially at 0.5, 0.25
  and 0 of the freestream speed (the inlet still drives Mach 1.8) runs 300 steps with no
  rejected trial, 0.5 runs 3000 steps (`t` = 67, 3.4 diameters; density 0.39 to 5.1, `T` 0.82
  to 1.69, the wake's reverse flow growing to `u_x` = -0.37); more viscosity (Reynolds 30)
  stops at step 161 and less (3000) at step 56. The first-order reconstruction never makes the
  cold cell. The SL case benefits too: to `t` = 40 the extremes over all frames are `T` 12.3
  and density 0.0036 from the impulsive start and `T` 1.80 and density 0.092 from 0.5 (the
  flow then takes longer to develop: stagnation density 2.1 at `t` = 40 against 5.0). Not
  done: a start option in the cases (the initializer reads the freestream speed for the
  initial velocity), the LBM case's start, and a positivity treatment of the cold cell.
- **One-cell protrusions are read wrongly** (a ghost per solid cell cannot be the reflection for
  fluid on both sides: a one-cell wall between two gases at rest passes 6 to 8 % of the mass; a
  ghost per reader, the image about the face along the read's own path, passes none on the side
  it handles, and cuts the staircase cylinder's drift from 1.2e-4 to -2.6e-5; prototype in
  scratch, adiabatic only, periodic wrap not handled). It did not decide the cylinder runs
  above: with an adiabatic wall the one-ghost version takes 800 steps at Mach 1.2 and 1.8.
- **Free-slip walls are refused** (`GhostWalls.refuse_for_semi_lagrangian`: a ghost cell
  needs the wall's normal; a cell diagonal to a corner has none), and a wall **does not
  move** (the ghost map, `mirror_sources`, is found once for the obstacle where it stands;
  `FiniteVolumeSolver` refuses to move a wall of this transport).
- **The K3-TVD limiter** dissipated a smooth shear mode of the channel by 2 (rate 2.0 of
  `nu (pi / H)^2`) on the read at the departure points, as it did in a periodic box; it is
  not the wall. The K3-TVD function of the flux read has the same defect (1.83 times the
  viscous rate: [realizability_edges.md](realizability_edges.md#open)).
- **Not measured:** an obstacle touching a periodic face (the mirror map clips at the edge of the
  grid; see [realizability_edges.md](realizability_edges.md#open)), curved geometry
  (a staircase, as the face-flux wall).

## Open

The open items of the domain edges, the limiter and the walls of the flux read (a wall that
meets a periodic face, `compressible_mhd` faces, the shear wave under the K3-TVD function) are
in [realizability_edges.md](realizability_edges.md#open). Here:

- **Who builds `Kinetics`: decided.** The solver, through `TrialSolver.setup_kinetics`
  (`neurde/solver/base/trial.py`). `NeurdeContext` cannot hold it: it is built
  before the velocity set and the physics instance exist (the context's own docstring), and
  `Kinetics` reads both. The population kind (`PopulationKind`: `"lbm"` or `"finite_volume"`) names
  what the physics declares, not a method.
- **The collision: decided.** The transport takes the `collided` populations of
  `FiniteVolumeCollision.collide_populations` (`neurde/solver/finite_volume/collision/collision.py`; `a f + b f^eq` with
  `a = (2 tau - dt) / (2 tau + dt)`, the Prandtl heat-flux shift at `Pr != 1`): the LBM BGK in
  its trapezoid form, the same algebra, in the cell's frame. The bar-plus populations are the
  face-flux transport's own (`neurde/solver/finite_volume/transport/dugks/bar_plus.py`).
- **Prandtl.** The acoustic oracle (`tests/support/finite_volume_acoustics.py`, used by
  `tests/solver/finite_volume/test_semi_lagrangian_transport.py`) relaxes both populations at one `tau`
  (`Pr = 1`, not re-checked); at the default `Pr = 0.71` the real step's heat flux differs from
  the oracle's by order `mu`, and the oracle does not model that.
- **Domain decomposition** is refused for every finite-volume transport
  (`supports_domain_decomposition = False`). A decomposed flux read needs the halo to cover
  its reach (`FluxRead.reach`) and the neighbours' raw moments, which cross it as
  raw-moment tensors, not populations. See also item 4 of
  [interpolated streaming](interpolated_streaming.md).
- **Moving geometry**: a moving wall of this
  transport is refused. The route is an ALD-style impermeable solid and refill
  ([ALD impermeable particles](ald_impermeable_particles.md)) with the momentum exchange in a
  Galilean-consistent wall frame by a corrected MEA
  ([Lorenz et al., 2009](mea_lorenz_2009.md); [Chen et al., 2013](mea_chen_2013.md)).

## References

- Dorschner, B., Bösch, F., and Karlin, I. V. (2018), “Particles on Demand for
  Kinetic Theory,” _Phys. Rev. Lett._ 121, 130602,
  [doi:10.1103/PhysRevLett.121.130602](https://doi.org/10.1103/PhysRevLett.121.130602).
- Kallikounis, N. G., Dorschner, B., and Karlin, I. V. (2022), “Particles on
  demand for flows with strong discontinuities,” _Phys. Rev. E_ 106, 015301,
  [doi:10.1103/PhysRevE.106.015301](https://doi.org/10.1103/PhysRevE.106.015301).
- Dorschner, B., Chikatamarla, S. S., Bösch, F., and Karlin, I. V. (2015),
  “Grad's approximation for moving and stationary walls in entropic lattice
  Boltzmann simulations,” _J. Computational. Phys._ 295, 340–354,
  [doi:10.1016/j.jcp.2015.04.017](https://doi.org/10.1016/j.jcp.2015.04.017).
- Kallikounis, N. G. and Karlin, I. V. (2024), “Particles on demand method:
  theoretical analysis, simplification techniques, and model extensions,”
  [arXiv:2302.00310](https://arxiv.org/abs/2302.00310).

- Hosseini, S. A., Bhadauria, A., and Karlin, I. V. (2024), "Probing
  double-distribution-function models in discrete-velocity Boltzmann methods for highly
  compressible flows: Particles-on-demand realization," _Phys. Rev. E_ 110, 045313.
- Bhadauria, A. and Karlin, I. V. (2024), "High speed flows with particles on demand:
  Boundary conditions," _Computers & Fluids_ 271, 106152.
- Reyhanian, E., Dorschner, B., and Karlin, I. V. (2023), "Exploring shock-capturing
  physics for Particles on Demand simulation of compressible flows," _Computers &
  Fluids_ 263, 105947.
- Reyhanian, E., Dorschner, B., and Karlin, I. V. (2020), "Thermokinetic model of
  compressible multiphase flows," arXiv:2002.09217 (v2).
- Lentine, M., Aanjaneya, M., and Fedkiw, R. (2011), "Mass and momentum conservation for
  fluid simulation," _Eurographics/ACM SIGGRAPH Symposium on Computer Animation_.

## See also

- [The finite-volume solver](../../finite-volume/solver.qmd)
- [LBM boundary conditions](../../lattice-boltzmann/boundary-conditions.qmd)
- [ALD impermeable particles](ald_impermeable_particles.md)
- [Corrected MEA (Lorenz 2009)](mea_lorenz_2009.md)
- [Corrected MEA (Chen 2013)](mea_chen_2013.md)
