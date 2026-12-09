---
kind: plan
area: lbm
status: open
opened: 2026-10-11
---

# Thermal Robin face and link walls: what is left after their closures were analysed

**Status:** open. Nothing shipped authors a `robin` face; the thermal link
walls (`thermal: adiabatic | robin`) are in `li/adiabatic_cavity`, `li/robin_da4p8` and
`ibm/thermal_couette_link_wall`.

The Robin face and thermal walls (the face's partner one cell too deep; three times the flux; the
reaction's sign) are fixed and analysed in `docs/lattice-boltzmann/boundary-conditions.qmd` ("Robin
face and thermal walls"); the pressure outlet has its own note, `pressure_outlet_low_viscosity.md`. What is left:

- **Li's M scheme at small `face_distance` and low relaxation time.** The Robin face (and a link
  wall with $q < \tfrac12$) rebuilds the unknown by extrapolating from $E$ and the mid-link point,
  which is flux-exact and neutral from $\tau_G \approx 0.6$, but amplifies a grid-scale mode along
  the face below that: $|\lambda| = 1.13$ at $d = 0.1$, $\tau = 0.51$ (1.17 at $\tau = 0.501$),
  1.04 at $d = 0.25$, $\tau = 0.51$, and 1.014 at $d = 1$, $\tau = 0.501$; worse than the closure
  before at small $d$. Li's zero-flux bounce-back (Eqs. 21–22) is neutral there. **Proposal
  (untried on the real solver):** that form for the zero-flux part plus the flux term scaled by
  $1 + (\tfrac12 - d)/(\tau_G - \tfrac12)$ for $d < \tfrac12$ (the delivered flux fitted at
  $\tau = 0.6, 0.8, 1.2$), which needs the relaxation time of `G` at the face, and its Bouzidi
  counterpart for the walls.
- **The Robin face end to end.** It acts on `G` only; no shipped case authors it and a face holds one
  condition, so `F` at the same face is left to the stream. Its flux, conservation and stability
  are measured on the scalar model and its formulas on the real solver's own face, not in a
  rollout. A face that carries both `F` and `G` closures would close that.
- **A curved wall's flux.** A fluid node's links split the increment of one face element, so a
  curved Bouzidi wall delivers $F$ per exposed fluid node, not per unit of the surface's length (up
  to a factor $\sqrt2$ on a diagonal staircase). Weighting by the surface normal of each link would
  fix it; `BoundaryLinkSet.normal` holds each link's discrete axis normal and no condition reads it.
- **Thermal walls sample batch 0.** `RobinWall` and the flux scale are read at the link nodes of
  the first sample of the batch only (`_at_fluid_links`), so a batch of states at different
  temperatures gets the first one's flux. No shipped case batches a wall.
- **The Damkohler mapping.** `lattice_reaction_rate` in `simulations/li/initialize.py` takes
  $\alpha = \nu/\mathrm{Pr}$; the temperature of a closed box relaxes as $D = 0.040$ (the fit on the closed-box
  probe, in `docs/lattice-boltzmann/obstacle-walls.qmd`, "Robin face and thermal walls"; the scripts are not
  part of the repository) against $\nu/\mathrm{Pr} = 0.035$ and
  $\gamma\nu/\mathrm{Pr} = 0.049$, so the case's Da is the paper's to within that ambiguity. The
  right diffusivity for an energy equation with $\kappa = \rho c_p \alpha$ is $\kappa/(\rho C_v) =
  \gamma\alpha$; an isobaric entropy mode (a periodic box) would settle $\alpha$ itself.
