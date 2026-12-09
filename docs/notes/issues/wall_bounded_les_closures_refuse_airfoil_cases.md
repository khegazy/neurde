---
kind: issue
area: lbm
status: open
opened: 2026-12-03
---

# The eddy-viscosity closures refuse any case with a wall, so an airfoil has no LES closure

**Status:** open. Read from the code, not run on an airfoil.

## Summary

The WALE, Vreman, sigma and DGSM closures read the velocity gradient with a periodic central stencil
(`neurde/solver/lbm/subgrid/eddy/gradient.py`). `require_periodic_stencil` refuses a domain that is not periodic
on every axis, a domain with link-wall obstacles and a domain decomposed over ranks. The `naca0012` case has an
inflow face, outflow faces and a link-wall body, so each closure refuses it. A 3D slab around a wing is periodic
only in the span, so it is refused too.

## What is missing

- A gradient stencil that respects a wall. The one-sided stencil near a link wall can take the wall position from
  the link fractions of `Airfoil.link_fractions` (`docs/notes/plans/airfoil_inverse_design.md`, step 1).
- A wall model, or a wall-resolved grid. No wall model exists in the repository.
- A validation case with a wall. The closures are validated on the Taylor-Green vortex and on doubly periodic
  cases only. A flat-plate boundary layer is the first case with a known reference.

## What a closure does not fix

_Literature, not measured here._ Vreman, WALE and sigma vanish in laminar shear, so they add no damping to a
Tollmien-Schlichting wave and no resolution to a laminar boundary layer. They lower the cost after transition. A
wall-modelled LES assumes a turbulent wall layer, so it cannot predict transition. Laminar-flow airfoils depend on
transition, so those closures help the turbulent part of the flow only.

The continuum immersed boundary is not refused by `require_periodic_stencil`. The docstring of the immersed-boundary
body says that the body is not in the stencil. Whether a closure is sound next to such a body is not checked.
