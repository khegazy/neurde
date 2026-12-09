// The kinetic transformer, and one of its layers. The layer moves the populations with a
// learned transport and relaxes them with a learned collision. Both keep the mass and the
// momentum of the grid for every weight. The proof is on the page "Learned architectures".

#import "style.typ": *

#let kinetic-transformer(..args) = net(
  ..args,
  tensor((0, 1), lab[observables][$(rho, bold(u))_t$], name: <in>),
  fixed((1, 1), lab[scale][$tilde(m)$], name: <scale>),
  fixed((2, 1), lab[lift][populations $f_q$], name: <lift>),
  constrained((3, 1), lab[layer][transport, then collision, $times n$], name: <layer>, extrude: (0, 3, 6)),
  fixed((4, 1), lab[moments][$rho = sum_q f_q$, $rho bold(u) = sum_q bold(c)_q f_q$], name: <moments>),
  tensor((5, 1), lab[next observables][$(rho, bold(u))_(t+1)$], name: <out>),
  flow(<in>, <scale>),
  flow(<scale>, <lift>),
  flow(<lift>, <layer>, tag[$f$]),
  flow(<layer>, <moments>, tag[$f$]),
  flow(<moments>, <out>),

  // The hidden stream reads the observables and the populations and sets the gates of the layer.
  learned((2, 0), lab[embed][$tilde(m)$, $tilde(f)$, position], name: <embed>),
  side(<scale>, <embed>, corner: "|-"),
  side(<embed>, <layer>, corner: "-|", tag[$h$]),
)

#let kt-layer(..args) = net(
  ..args,
  tensor((0, 0), lab[tokens][$h_l$], name: <h-in>),
  learned((1, 0), lab[hidden stream][conv, attention, MLP], name: <stream>),
  tensor((1, -1), lab[tokens][$h_(l+1)$], name: <h-out>),
  tensor((0, 1), lab[populations][$f_l$], name: <f-in>),
  constrained((2, 1), lab[transport $cal(T)$][$sum_x f_q$ kept], name: <transport>),
  constrained((3, 1), lab[collision $cal(C)$][$Delta f in ker M$], name: <collision>),
  tensor((4, 1), lab[populations][$f_(l+1)$], name: <f-out>),
  flow(<h-in>, <stream>),
  flow(<stream>, <h-out>),
  flow(<f-in>, <transport>),
  flow(<transport>, <collision>),
  flow(<collision>, <f-out>),
  flow(<f-in>, <stream>, corner: "-|", tag[$tilde(f)$]),
  side(<stream>, <transport>, corner: "-|", tag[flux gate $eta_q (x, d)$]),
  side(<stream>, <collision>, corner: "-|", tag[$delta(x)$]),
)
