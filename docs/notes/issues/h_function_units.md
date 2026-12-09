---
kind: issue
area: units
status: open
opened: 2026-09-14
---

# The H function is labelled `"-"`, but `log F` is only defined on lattice-frame populations

**Status: OPEN — possibly not a problem; flagged for a closer look.** Raised
September 2026 while giving the distributions physics-derived physical units
(`docs/utils/units.qmd`). Nothing is known to be wrong today, and nothing changes
numerically for a `units: lattice` run. The issue exists because `"-"` is a
positive claim of dimensionlessness, and once `F` carries a physical dimension
that claim is no longer obviously true for the diagnostics computed FROM `F`.

**The answer depends on what unit one assigns the H function**, which is exactly
the question this file does not settle.

## TL;DR

`h_function` takes the logarithm of a population. Once populations are dimensional,
the argument of that logarithm is dimensional, and `H` stops being a quantity
that any single multiplicative factor can convert — it picks up an _additive_
term under a change of unit system (§2). It is currently labelled `"-"`, which is
the pragmatic lattice-frame choice but is not a derivation.

A second diagnostic, `hellinger`, is a cleaner case: it has a well-defined
dimension of `[F]^(1/2)` and would convert by `sqrt(C)`, yet is also labelled
`"-"` (§3).

## 1. What is computed

`Hfunction` (`neurde/calculators/populations.py`) records
the Boltzmann H:

```text
H = Sum_q F_q * (log F_q - log w_q) = Sum_q F_q * log(F_q / w_q)
```

delegating to `entropy_h` (`neurde/nonlinear/entropy_root.py`).
The lattice weights `w_q` are dimensionless and sum to 1, so `F_q / w_q` carries
the full dimension of `F_q` — a density in most physics, a length in shallow
water.

Its label is set centrally to `None` (rendered `"-"`) in the core variable table
(the pure-numbers block of `neurde/units/quantities.py`), alongside `hellinger`; the comment there already calls `h_function` a
lattice-frame diagnostic. `docs/utils/units.qmd` documents the `"-"`
and links this note.

## 2. Why the label is not merely a typo — the additive term

Write the physical populations as `F_phys = C * F_lat`, with `C` the scale factor
the distribution now carries (its moment's factor). Then

```text
H_phys = Sum_q (C F_lat) * (log(C F_lat) - log w)
       = C * Sum_q F_lat * (log C + log F_lat - log w)
       = C * H_lat  +  C * log(C) * Sum_q F_lat
       = C * H_lat  +  C * log(C) * rho_lat
```

So `H_phys` is **not** `C * H_lat`. The extra `C log(C) rho_lat` term means no
scale factor exists that converts `H` between unit systems: it is not a
multiplicative quantity at all. That is a genuinely different situation from
every other entry in the table, where a variable's dimensions fix one factor.

Two consequences worth noting:

- When `C = 1` — every `units: lattice` run, which is the identity gauge — the
  additive term vanishes and `H_phys = H_lat` exactly. **Nothing observable
  changes today.**
- The `"-"` label is therefore correct _as a statement about lattice-frame runs_
  and unexamined for physical ones.

## 3. `hellinger` is a separate, cleaner case

`HellingerDistance.forward` (`neurde/calculators/populations.py`)
computes

```text
hellinger = || sqrt(F) - sqrt(Feq) ||_2 / sqrt(2)
```

which has dimension `[F]^(1/2)` and would convert by `sqrt(C)` — a perfectly
ordinary multiplicative factor, and one the label grammar can already spell
(`kg^(1/2)/(m^(1/2)*s)` is how MHD writes the magnetic field). So unlike `H`,
this one _could_ simply be given its dimension. It is labelled `"-"` today.

## 4. Why this may well not be a problem

Stated plainly, because it is the likeliest outcome:

- **The standard treatment has the same feature.** Continuum kinetic theory
  writes `H = Integral f log f dv`, whose argument is likewise dimensional. The
  usual reading is that `log` acts on `f` measured in some implicit reference
  unit, and only _differences_ of `H` carry physical meaning. In the additive
  term above, `C log(C) rho` is constant at fixed density, so it cancels from
  `Delta H` — which is what an H-theorem statement or an entropy-production
  diagnostic actually uses.
- **No numerical path is affected.** The entropic machinery (`entropy_alpha` and
  the Newton step in `entropy_root.py`, `entropy_h` inside stability) runs on the
  in-memory populations, which stay lattice-frame everywhere; conversion happens
  only at the recording boundary. So the solve is bit-identical regardless of how
  this is resolved.
- **Nearly every tracked case is `units: lattice`**, where `C = 1` makes the
  whole question moot. The exceptions are SI: the test fixture
  `simulations/testing/minimal_weakly_optimal.yaml` and the three acoustic
  `simulations/acoustic/xia-*.yaml` cases (list them with
  `git grep -n 'units: SI\|system: SI' -- simulations`).

## 5. What to look at

1. Decide what `H` _means_ dimensionally. Plausible positions: (a) it is a
   lattice-frame diagnostic by definition and `"-"` should be replaced by an
   explicit "lattice frame" marker rather than a dimensionless claim; (b) it
   carries `[F]` and the log is understood relative to an implicit reference,
   in which case the reference belongs in the metadata; (c) only `Delta H` is
   recordable and the absolute value should not be written at all.
2. Decide whether `hellinger` should simply take `[F]^(1/2)` and its `sqrt(C)`
   factor, which needs no new machinery.
3. If a "lattice frame" marker is wanted, it needs its own sentinel distinct
   from `None` (a pure number), since the table at
   `neurde/units/quantities.py` has no way to say "lattice frame only".

## Cross-references

- `docs/utils/units.qmd` — the physics-derived population units that raise this
  question, and where the current `"-"` for these diagnostics is documented
  (the dimensionless table row and the paragraph under it).
- [Moments of the populations](../../kinetic-theory/compressible.qmd#moments-of-the-populations) — the neighbouring
  case where a label is dimensionally right but invites a wrong inference.
