---
kind: decision
area: lbm
status: decided
opened: 2026-07-23
---

# Single-population multi-speed thermal LBM (Klass-style)

**Status:** decided, recovered unchanged from `docs/issues/thermal_multispeed_lbm.md` of commit `ca526f82c` (2026-07-24, branch `feat/motion`). The note is a record. It names `experiments/lodi/`, which is now `simulations/lodi/`, and `cbc_lodato_corners.md`, which is not in the repository. The decision stands as written: single-population multi-speed thermal LBM is deferred, and the `lodi` cases stay on the D2Q9 `F` and `G` populations.

**Status:** deferred future direction. Hold off for now; thermal CBC and
Klass-style demos stay on neurde’s **D2Q9 `F`+`G`** stack
([LBM Boundary Conditions](../../lattice-boltzmann/boundary-conditions.qmd)
`CharacteristicOutflow`, `experiments/lodi/`).

## Context

Klass, Gabbana, and Bartel (arXiv:2307.16766) recover thermal NSF from a
**single** distribution on **D2Q17 / D2Q37** (Hermite order 3–4), with
paper nondim \(T_0 = 1\) and stencil \(c_s\) from their Appendix B. Open
faces use **layerwise** CBC: max speed \(M = 3\) implies three missing
population layers, each with its own LODI/CBC macro ODE.

Neurde’s compressible thermal path is **double-distribution** `F`+`G` on
D2Q9 (+ learned closure / Levermore on `G`). Continuum CBC observables
(`CharacteristicOutflow`) do **not** require multi-speed lattices; the
`lodi/` cases adapt paper geometry / relative amplitudes to
\(T*0 \approx 0.2\) so D2Q9+Levermore stays stable. That validates NRBC
behavior under \_neurde’s* discrete NSF, not bitwise paper tables.

The finite-volume solver already uses **D2Q16** for Grad / frame-aware integrators — a
different product. Do not conflate D2Q16 with Klass D2Q17/37 thermal LBM.

## Mesoscopic CBC \(\mathbb{V}\) (gated on multi-speed)

Finite-difference viscous \(\mathbb{V}\) on D2Q9 ships with
`CharacteristicOutflow` (`viscous: true` on `cbc` / `cbc_relax`; see
[LBM Boundary Conditions](../../lattice-boltzmann/boundary-conditions.qmd)). That
matches Klass’s own D2Q9 path (CBC-RELAX-FD): single-speed stencils do not
recover the heat-flux moment needed for their mesoscopic \(\mathbb{V}\).

Klass’s preferred coupling (D2Q17/37) evaluates viscous terms from
Chapman–Enskog / noneq moments at the adjacent bulk node, e.g.

- \(\mu \partial*{jj} u_k\) from \(\nabla_j \cdot\bigl(-(1-\tfrac12\tau)\sum_i c*{i,j}c\_{i,k} f_i^{\mathrm{neq}}\bigr)\)
- \(\kappa\)-Laplacian / \(\mathrm{div}\,\mathbf{q}\) from the third-order
  peculiar-velocity moment of \(f\)

then freezes those contributions over the face RK4/Euler step.

**When multi-speed lands, this issue owns upgrading CBC \(\mathbb{V}\):**

- Add a `viscous: mesoscopic` (or equivalent) path beside FD.
- Require a stencil that recovers the needed heat-flux / stress moments
  (D2Q17 minimum; D2Q37 preferred in the paper).
- Keep FD as the D2Q9 / dual-pop fallback; do not remove it.
- Validate on `lodi/vortex` viscosity scans (paper’s FD-vs-mesoscopic
  stability contrast at high \(\nu\)).

Until then, document that “full paper CBC+\(\mathbb{V}\)” ≠ “FD \(\mathbb{V}\)
on F+G,” and point readers here rather than reopening Phase 3.

## Dual-pop vs single-pop multi-speed (why this might return)

|                    | Dual-pop D2Q9 (`F`+`G`)          | Single-pop D2Q17/37                                             |
| ------------------ | -------------------------------- | --------------------------------------------------------------- |
| Cost / streaming   | Cheap, halo width 1              | Q = 17–37, \(M = 3\) layers                                     |
| Prandtl / τ        | Separable (momentum vs energy)   | Often \(\mathrm{Pr}=1\) under pure BGK unless MRT / corrections |
| Thermal moments    | Limited by `G` model             | Higher-order heat flux / NSF recovery                           |
| CBC \(\mathbb{V}\) | FD Laplacians only (Phase 3)     | Mesoscopic stress / heat-flux \(\mathbb{V}\)                    |
| BCs                | One face plane; existing CBC     | Layerwise CBC + fat corners                                     |
| Fit today          | Current scheme + learned closure | New scheme + lattice + Hermite EQ                               |

**Pros of revisiting multi-speed later:** paper-faithful thermal LBM at
\(T_0 = 1\); **mesoscopic** CBC \(\mathbb{V}\) (above); closer match to Klass
error / reflection figures if that becomes a product goal.

**Cons / cost:** new `@register_scheme` (almost certainly — not a YAML
toggle on `compressible_fluids`), D2Q17/37 lattice + Hermite equilibrium,
layerwise `CharacteristicOutflow`, multi-speed Dirichlet / NEEP, DD
halos, mesoscopic \(\mathbb{V}\) wiring, and corner policy interaction with
`cbc_lodato_corners.md`.

## Scope when revisited

- Lattice presets + weights / \(c_s\) (paper App. B).
- Single-pop thermal scheme: `dist_labels = ["F"]`, observables from moments of
  one \(f\) (density, velocity, temperature / energy).
- Hermite / high-order equilibrium registered like other learned closure analytics.
- Extend CBC to **layerwise** faces (\(M = \max |c\_{i,n}|\)); reuse
  continuum LODI / CBC+\(\mathbb{T}\) / RELAX algebra where possible.
- **Mesoscopic \(\mathbb{V}\)** for `CharacteristicOutflow` (see section
  above); FD remains available for low-order stencils.
- Validation: re-run `experiments/lodi/` (or a sibling family) at paper
  \(T_0 = 1\) and compare qualitative reflection / vortex exit to D2Q9
  F+G baselines — not a requirement for bitwise \(e_Z\) match.

## Non-goals (for now)

- Do **not** block Lodato corners or dual-pop CBC demos on this.
- Do **not** treat Phase-3 FD \(\mathbb{V}\) as incomplete — it is the
  supported D2Q9 path; mesoscopic \(\mathbb{V}\) waits on multi-speed.
- Do **not** add D2Q17/37 “for CBC alone” while demos remain on F+G.
- Do **not** treat D2Q16 / finite-volume solver as a substitute for Klass thermal LBM.
- Dual-pop \(T_0\) / amplitude adaptations in `lodi/` stay the supported
  path for NRBC engineering on the current stack. Those cases emit a
  **runtime warning** on simulate (and YAML / Quarto callouts) so they are
  not mistaken for paper-faithful discrete NSF.

## References

- Klass, F., Gabbana, A., and Bartel, A. (2023), “Characteristic Boundary
  Condition for Thermal Lattice Boltzmann Methods,”
  [arXiv:2307.16766](https://arxiv.org/abs/2307.16766).
- Shan, X., Yuan, X.-F., and Chen, H. (2006), _J. Fluid Mech._ (Hermite /
  multi-speed thermal LBM pedigree cited therein).
