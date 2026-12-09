// The vanilla transformer, and the hidden-stream block that it shares with the kinetic
// transformer. The equations are on the page "Learned architectures".

#import "style.typ": *

#let vanilla-transformer(..args) = net(
  ..args,
  tensor((0, 1), lab[observables][$(rho, bold(u))_t$], name: <in>),
  fixed((1, 1), lab[input map][$tilde(m) = (m - mu) / sigma_"in"$], name: <scale>),
  learned((2, 1), lab[embed][linear in $tilde(m)$, $tilde(f)$, position], name: <embed>),
  learned((3, 1), lab[hidden stream][$times n$ blocks], name: <stream>, extrude: (0, 3, 6)),
  learned((4, 1), lab[head $W_"out"$][linear, starts at 0], name: <head>),
  fixed((5, 1), $+$, name: <add>, shape: "circle"),
  tensor((6, 1), lab[next observables][$m_(t+1) = m_t + sigma_"out" y$], name: <out>),
  flow(<in>, <scale>),
  flow(<scale>, <embed>),
  flow(<embed>, <stream>),
  flow(<stream>, <head>),
  flow(<head>, <add>),
  flow(<add>, <out>),

  // The lift of the observables to populations feeds the embedding and every block.
  fixed((2, 0), lab[lift][$tilde(f)_q$, second-order equilibrium], name: <lift>),
  side(<scale>, <lift>, corner: "|-"),
  side(<lift>, <embed>),
  side(<lift>, <stream>, corner: "-|", tag[$P_l tilde(f)$ in each block]),

  // The answer adds to the observables of the window.
  side(<scale>, (1, 2), (5, 2), <add>, tag[$m_t$]),
)

#let stream-block(..args) = net(
  ..args,
  tensor((0, 1), lab[tokens][$h$, one per cell], name: <in>),
  learned((1, 1), lab[add][$h + P_l tilde(f)$], name: <inject>),
  learned((2, 1), lab[conv][periodic $3 times 3$, GELU], name: <conv>),
  learned((3, 1), lab[attention][global, multi-head], name: <attn>),
  learned((4, 1), lab[MLP][two layers], name: <mlp>),
  tensor((5, 1), lab[tokens][$h$ for the next block], name: <out>),
  tensor((1, 0), lab[scaled populations][$tilde(f)$], name: <f>),
  flow(<in>, <inject>),
  flow(<inject>, <conv>),
  flow(<conv>, <attn>),
  flow(<attn>, <mlp>),
  flow(<mlp>, <out>),
  side(<f>, <inject>),
  ..group((<conv>, <attn>, <mlp>), [three residual updates, each after a layer norm], "updates"),
)
