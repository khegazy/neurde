// The closure network `mlp`: a coefficient branch over the observables of a cell, a basis branch
// over the lattice velocities, their contraction, and the output form. The defining equations
// are on the page "Learned architectures" and "Renormalizations".

#import "style.typ": *

#let closure-mlp(..args) = net(
  ..args,
  // The basis branch runs on the lattice and never reads the cell.
  tensor((1, 0), lab[$bold(c)_q$][lattice velocities], name: <lattice>),
  learned((2, 0), lab[$phi$ branch][basis MLP, $phi(bold(c)_q) in RR^p$], name: <basis>),
  flow(<lattice>, <basis>),

  // The coefficient branch reads one cell.
  tensor((0, 1), lab[$(rho, bold(u), T)$][observables of one cell], name: <observables>),
  fixed((1, 1), lab[input map $chi$][none, or dimensionless], name: <chi>),
  learned((2, 1), lab[$lambda$ branch][coefficient MLP, $lambda in RR^p$], name: <coeff>),
  fixed((3, 1), lab[contract][$z_q = sum_k lambda_k phi_k$], name: <contract>),
  fixed((4, 1), lab[output form][$g_q = F(z_q; rho, E, w_q)$], name: <form>),
  tensor((5, 1), lab[$g_q$][populations, $q = 1 dots Q$], name: <pop>),
  flow(<observables>, <chi>),
  flow(<chi>, <coeff>),
  flow(<coeff>, <contract>),
  flow(<basis>, <contract>, corner: "-|"),
  flow(<contract>, <form>),
  flow(<form>, <pop>),

  // The output form reads the observables again for its scale.
  tensor((4, 2), lab[$rho, E, w_q (T)$][scale of the form], name: <scale>),
  side(<scale>, <form>),
)
