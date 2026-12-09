---
kind: issue
area: lbm
status: open
opened: 2026-10-19
---

# The pressure outlet at low viscosity: what is not settled

**Status:** open. The outlet (`PressureOutlet`: non-equilibrium extrapolation plus a face node
collided at `tau_floor`, `docs/lattice-boltzmann/domain-boundaries.qmd`, "Pressure outlet") is
stable on the real solver up to $0.3\,c_s$ and down to $\tau \approx 0.5006$; what is not
settled follows.

- **A better closure exists and is not built.** Equilibrium at `(rho_b, u_E)` plus the
  Chapman–Enskog non-equilibrium rebuilt from finite-difference velocity gradients (`ce` in
  the replica's `jy_closures.py`, scratch that is not kept: $f^{(1)}_\alpha = -\tau\, w_\alpha \rho_b / \theta\, [(c_x^2 - \theta) S_{xx} +
  (c_y^2 - \theta) S_{yy} + 2 c_x c_y S_{xy}]$, $\partial_x$ one-sided at $E$, $\partial_y$
  central, on the post-stream observables). Against the population extrapolation, in the replica: worst
  growth at $\tau = 0.5006$ of $+0.0015$ / $+0.0034$ against $+0.0067$ / $+0.0181$ (0.1 / 0.3
  $c_s$), stable without a floor from $\tau = 0.503$, Poiseuille position within $0.07$ cell, pulse
  reflection $-0.997 / -0.985 / -0.942$ against $-0.986 / -0.970 / -0.912$. With the floor both
  are stable at $\tau \le 0.5006$ up to $0.3\,c_s$. It needs the lattice's Hermite stress
  projection (D2Q9 only as written), where the extrapolation needs only the physics'
  equilibrium, and has not been run on the solver, a thermal physics or in 3D. The loop-gain
  criterion does not rank it above the extrapolation with the floor (below).
- **$\tau \lesssim 0.5006$ and the loop-gain criterion.** The worst-case round-trip gain of the
  inlet-outlet loop (scattering of a semi-infinite bulk against each face, maximised over
  propagation phases; it matches the Jacobian eigenvalue of a channel to $10^{-9}$) falls from
  $57$ to $424$ for the extrapolation alone to $1.2$ to $3.5$ with the floor at $\tau \le 0.5006$,
  and is $0.5$ to $0.9$ from $\tau = 0.509$; it is not $\le 1$ at $\tau \le 0.5006$ for any outlet
  variant tried (the extrapolation, with or without the floor and at $\beta = 0$, $0.5$, $0.6$, the
  gradient-based closure, anti-bounce-back, face collisions to $\tau = 1$). The maxima at a
  transverse wavenumber move with the number of frequency points (the inlet alone at
  $k_y = 0.5$, at rest, $\tau = 0.5006$: $1.2$ with 40 points, $5.4$ with 160; the outlets show
  the same), because they sit at mode degeneracies where the flux normalisation blows up. So the
  gain is a lower bound there and not a pass/fail test: decide a closure by the Jacobian growth
  over several lengths and transverse sizes. A treatment of the degeneracies is not done.
- **The face floor's local viscosity.** A node at $\tau_{\mathrm{face}} > \tau$ is a shear-viscous
  resistance of about $1.2\,(\nu_{\mathrm{face}}/\nu - 1)$ cells in a shear-driven channel
  (replica: $0.8$ cell at $\tau = 0.53$, $2$ cells at $0.52$, none from $0.55$): a pressure error
  of order $\nu_{\mathrm{face}}$ times the shear at the face. Which moments carry the stabilisation
  is not clean: the energy mode and the normal stress together stop the one-dimensional growth
  with no shear cost (zero position error), and fail with transverse structure at $0.3$ to
  $0.4\,c_s$; relaxing every moment except the shear to 1 grows $+0.077$ (8 cells across, $0.4\,c_s$);
  ghost modes alone do nothing. A moment-wise floor that is stable everywhere is not found.
- **The inlet.** The reset inlet (the equilibrium of a fixed state on the whole face node) is not
  the cause: a velocity inlet taking the density from the interior, with or without a first-order
  time filter, leaves the loop gain as it was and removes some damping at $\tau = 0.509$. Yu, Mei &
  Shyy (_Progr. Comput. Fluid Dyn._ 5, 2005) propose an interpolation-based inlet that reduces the
  reflection of pressure waves; the formulas are not in the abridged preprint and it is untried.
- **Not measured.** The Poiseuille position is a numpy replica, not the solver (`tests/simulations/test_poiseuille_channel.py` composes an inlet, a pressure outlet and two
  halfway walls on the solver and checks the parabola and the pressure slope, not the
  $0.07$-cell position);
  domain decomposition, compile and GPU runs, 3D, the thermal `G` path against a closed form,
  and a forced physics: the non-equilibrium extrapolation is reported to leak mass under an obstacle
  force at walls (_Energies_ 11, 2585, 2018), which was not checked for an outlet of the shallow-water
  physics (Coriolis, hydrostatic source).
- **Above $0.3\,c_s$.** $+0.006$ per step at $0.4\,c_s$ (64 cells by 8, with or without the floor)
  and the periodic BGK bulk grows from $0.5\,c_s$ ($+0.05$): outside what an outlet can repair.
  KBC with this outlet at $\nu = 2\times10^{-4}$, $0.3\,c_s$ is flat over 4000 steps, with a rise
  from $4.6\times10^{-9}$ to $1.9\times10^{-8}$ in the last 2000; a run of about 10000 steps would
  settle it. KBC-central decays.
- **Published closures tried and left.** Junk & Yang's do-nothing and zero-normal-stress
  outflows (CiCP 2011, PCFD 2008; their diagonal rule for the zero-normal-stress one was illegible
  in the copy, so only the axis rule is the paper's) are stable only at low Mach and
  $\tau \ge 0.53$ and unstable at $0.3\,c_s$ down to $\tau = 0.53$ (a floor does not help), with
  a position error of $0.25$ to $0.8$ cell. The exact non-equilibrium extrapolation of Ju et al.
  (_Comput. Fluids_ 231, 2021), which shares the density mismatch over the unknowns so the node
  density is exactly the prescribed one, gives the pressure release of a free surface (pulse
  reflection $-0.998$ to $-0.997$) and the exact position, and is unstable ($+0.025$ to $+0.126$
  per step, $+0.0000$ to $+0.047$ with the floor): an exact Dirichlet is lossless, and the plain
  closure's loss ($-0.91$ at $0.3\,c_s$) is what keeps the channel stable.
