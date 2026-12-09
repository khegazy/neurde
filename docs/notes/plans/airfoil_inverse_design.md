---
kind: plan
area: lbm
status: proposed
opened: 2026-12-03
---

# Airfoil sections for inverse design: what exists and what comes next

> **Status (December 2026): the section layer is built, the rest is a plan.** Claims are marked
> _verified_ (run or read in this repo), _derived_ (arithmetic from a stated rule) or _hypothesis_
> (untested).

## What exists

- `neurde/obstacles/naca.py`: the analytic 4-digit, 5-digit and modified sections as torch functions of
  continuous parameters. A section gives an exact closed polygon in units of the chord. _Verified_ against the
  boundary conditions that [@Ladson1996] states, thin-airfoil theory and exact integrals
  (`tests/obstacles/test_naca.py`).
- `Airfoil` in `neurde/obstacles/geometry.py`: the cells whose centres lie inside the polygon, with pitch,
  placement, extrusion and a cleanup of one-cell slivers. The wall is halfway bounce-back on that mask, or Bouzidi
  with the exact link fractions.
- `flow_around_objects/naca0012`: the 7 by 4 chord Mach 1.5 case at chord Reynolds number 1e4. _Verified_ to run
  600 steps with no rejected step, a bow shock 17 cells ahead of the nose and the density jump of a normal shock.

## What the mask cannot give

The mask is a step function of every shape parameter. A design change that moves no cell centre across the
outline changes no cell of the mask, so the derivative of any mask-based quantity with respect to a parameter is
zero almost everywhere, and the quantity jumps at a flip. A gradient-free or surrogate-based method uses the mask as it
is. A gradient method needs a wall that is smooth in the parameters. The exact link fractions are that wall: the drag is
proportional to the change of the thickness through the cell flips (`airfoil_drag_smoothness_in_thickness.md`). A
marker-based immersed boundary is not measured.

## Order of work

1. **`Airfoil.link_fractions`** (built). The exact distance from a fluid node to the wall along each link, by the
   intersection of the link with the polygon and with the end caps of a finite span. It enables `geometry: bouzidi`
   for an `Airfoil`. _Verified_ against the fractions of a square, the fractions of a cylinder for the polygon of a
   circle and a search along each link for the first point inside the polygon (`tests/obstacles/test_link_fractions.py`).
2. **The smoothness test** (done, `docs/notes/research/airfoil_drag_smoothness_in_thickness.md`). With plain BGK and
   exact link fractions the drag at step 16000 is proportional to the change of the thickness from 1e-8 to 1e-4, and
   the slope does not break at a cell flip (rms residual about a line 3.1e-5). Halfway links give a drag that is
   constant between flips and jumps by 5e-4 to 8e-4 at each. The piecewise stabilizer breaks the proportional
   response at a change of 1e-6 (`piecewise_stabilizer_makes_the_flow_non_smooth_in_the_geometry.md`). The wall
   treatment is therefore not what limits a gradient method, and the stabilizer is.
3. **Torch immersed-boundary markers** for an `AirfoilSection`, to compare a marker-based wall with the exact link
   fractions on the same measurement. `markers_for_geometry` in `neurde/ibm/markers.py`
   is NumPy with a Python loop and covers `Cylinder`, `Sphere`, `Box` and `Mesh`. The markers of a section are the
   polygon vertices at equal arc length, which keeps them differentiable.
4. **Free-form sections.** A section given by CST coefficients or spline control points, as another thickness and camber
   pair or as a polygon source. A loader for tabulated ordinates covers the 6-, 7- and 8-series, which have no
   closed form [@Ladson1996].

Reverse-mode memory through thousands of separated-flow steps is _not measured_. The plan does not promise a
gradient through the solver.

## Cost of resolving the boundary layer

_Derived._ The Blasius thickness is about 5 c / sqrt(Re). A rule of 8 cells across it gives a chord of
8 sqrt(Re) / 5 cells.

| Re  | cells per chord | cells in 7 by 4 chords |
| --- | --------------- | ---------------------- |
| 1e4 | about 160       | 7e5                    |
| 1e5 | about 500       | 7e6                    |
| 1e6 | about 1600      | 7e7                    |
| 1e7 | about 5000      | 7e8                    |

The first inverse-design problems fit Re of 1e4 to 1e5 (small vehicles, turbines, laminar separation bubbles) and
compressible, shocked or unsteady flows with a chord of 150 to 500 cells. Transition is three-dimensional. A flight
Reynolds number needs a closure that works next to a wall, which `wall_bounded_les_closures_refuse_airfoil_cases.md`
records.
