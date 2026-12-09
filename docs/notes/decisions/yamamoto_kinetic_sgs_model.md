---
kind: decision
area: lbm
status: decided
opened: 2026-10-14
---

# Yamamoto's kinetic SGS model, and the hyperviscosity that followed: tried, not kept

**Status:** decided, recovered unchanged from `docs/issues/yamamoto_kinetic_sgs_model.md` of the commit before `6cad6e802`. The body is outdated. The names it uses are old. `BaseTurbulence` is now `BaseEddyClosure`, and the `turbulence:` key is now `subgrid.eddy`. The code and the probes it points to are not in the repository. The measurements and the decision stand as they were written on 2026-10-14.

## Yamamoto (2025)

K. Yamamoto, "Subgrid-scale model derived from the lattice Boltzmann equation", _Phys. Fluids_
37, 115148 (2025). The model is the isotropic part of the `O(Delta^2)` truncation error of the
D3Q27 SRT LBE (its Eq. 2), used as a volume force (its Eq. 3):

    F_a = -(Delta^2 / 12) d_a [ sum d_g u_m d_m u_g + 2 laplacian(p / rho) ]
          - (nu Delta^2 / 6) sum d_b^2 d_g^2 u_a

`nu` is the molecular kinematic viscosity, `Delta` the mesh size.

- **It is the scheme's own error.** The paper's premise is that the LBE already carries these
  terms (implicit LES). Added to an LBM run it counts them twice. Its a posteriori tests are in
  OpenFOAM's `pisoFoam` (incompressible finite volume, 64^3 Taylor-Green at Re 1600), not an LBM.
- **The gradient terms do nothing to the velocity.** `-d_a Phi` is absorbed by the pressure of an
  incompressible flow; in a weakly compressible LBM at Mach 0.1 it can only excite density waves.
  The paper says as much: the net dissipation comes from the last term alone.
- **That term is small where a closure is needed.** Its coefficient is `nu Delta^2 / 6`, the
  molecular viscosity, so at a high Reynolds number it is a few percent of the molecular
  dissipation. On the doubly periodic case (Re 50k, BGK with Smagorinsky `C_s = 0.1`, 3000 steps,
  the last step; a probe that is not part of the repository):

  | grid  | molecular | Smagorinsky | hyperviscosity term | term / Smagorinsky | term / molecular |
  | ----- | --------- | ----------- | ------------------- | ------------------ | ---------------- |
  | 64^2  | 4.1e-9    | 6.3e-9      | 1.4e-10             | 0.02               | 0.03             |
  | 128^2 | 3.1e-9    | 1.5e-9      | 1.5e-10             | 0.10               | 0.05             |

  BGK stops at step 675 on 64^2 and at 1183 on 128^2 without a closure; 3 to 5 % of the
  molecular dissipation does not hold it.

## The scale-selective closure that was built instead, and removed

`turbulence: {type: hyperviscosity, constant: C}`: `F = -L (nu_h L u)`, `nu_h = (C dx)^4 |S|`,
`L` the periodic nearest-neighbour Laplacian, taken after the collision. Implemented, tested (37
tests, 13 mutants killed) and removed because it does not earn its keep.

Doubly periodic case, 3000 steps, Mach 0.1; the step the run stops at (`completed` = all 3000):

| closure                                     | grid                | BGK                          | `regularized` | `recursive_regularized` |
| ------------------------------------------- | ------------------- | ---------------------------- | ------------- | ----------------------- |
| none                                        | 32^2 / 64^2         | 462 / 675                    | completed     | 1348 / 2502             |
| Smagorinsky `C_s = 0.1`                     | 32^2, 64^2          | completed                    | completed     | completed               |
| hyperviscosity `C = 0.18`                   | 32^2 / 64^2         | 466 / 689                    | completed     | 1352 / 2504             |
| hyperviscosity `C = 0.5`                    | 32^2 / 64^2         | 914 / 2993                   | completed     | 1374 / 2505             |
| hyperviscosity `C = 0.8`                    | 32^2 / 64^2 / 128^2 | 2135 / completed / completed | completed     | 1354 / 2551 / completed |
| hyperviscosity `C = 1.2`                    | 32^2 / 64^2         | completed                    | completed     | 1358 / 2552             |
| constant `nu_h = 1/64` everywhere           | 32^2 / 64^2         | completed                    | completed     | 1374 / 2570             |
| constant `nu_h = 1/32` (the cap) everywhere | 32^2 / 64^2         | completed                    | completed     | 1558 / 2520             |

- It holds BGK only from `C ~ 0.8`, near its cap, and does nothing for `recursive_regularized`
  at 32^2 and 64^2: what blows up there is in the kinetic (ghost) modes, which a force on the
  velocity does not reach and a raised relaxation time does. The constant-`nu_h` rows take the
  strain estimate out of the question.
- Above `nu_h = 1/64` the explicit step damps the grid-scale mode less per step (`|1 - nu_h
64|`), so the cap is also the limit of what the term can do.
- Open: a shear wave through the solver loses more to it than the semi-discrete equation says
  at strong coupling (1.8 times at `C = 0.9`, 300 steps; within 1 % at `C = 0.6`, 100 steps).
  The momentum delivered per step is exact; the cause was not found.

### What to reuse for a force-type or stencil-based closure

The code is kept outside the repository
(the closure, its tests, the preset, and a patch for the interface).

- **Interface.** `BaseTurbulence` gained `after_collision(solver, fields)` (what the unresolved
  scales add to the collided populations) and `require_domain(periodic_axes, obstacles,
decomposed)` (a closure with a stencil refuses what it cannot wrap), called from
  `LBMIntegrator.collide` and `refresh_spatial`, with no-op defaults; `forward` defaults to the
  scheme's time scale. A closure acting through a stencil (WALE, Vreman) needs `require_domain`;
  one acting through a force (a macroscopic-velocity forcing such as the Tau-orthogonal closure
  of the 2026 LBM paper) needs `after_collision`.
- **A momentum source with no half-step convention**: after the collision,
  `S_i = feq_i(rho, u + F/rho) - feq_i(rho, u)` through `forcing.edm.equilibrium_at_velocity`
  (it rewrites `Feq`: put it back), `rho` the observables' density the equilibrium is built on.
  It moves no mass and adds exactly `F` to the cell.
- **A force that is exactly conservative and dissipative on the grid**: write it as
  `F = -L (nu L u)` with `L` self-adjoint (summation by parts), cap `nu` at `2 / lambda_max(L)^2`.
- **Oracles** that did not share the code: the Fourier symbol of the discrete operator,
  summation by parts, the strain of a sine wave in closed form, and the semi-discrete equation on
  a line for a shear wave (compare the added decay as a share of what the viscosity leaves, since
  the solver's first step loses a little of the wave).
- **The strain**: the Chapman-Enskog strain of the non-equilibrium stress (Smagorinsky's, in
  `neurde/solver/lbm/subgrid/eddy/smagorinsky.py`) oscillates from step to step at `tau` just above 1/2 and is no strain at
  the grid scale (a wave eight cells long: a fifth to twice the central difference); a closure
  that acts at the grid scale should difference the velocity.
