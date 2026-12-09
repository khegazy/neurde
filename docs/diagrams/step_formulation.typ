// What every network surrogate does around its network: scale the frames of the window, run
// the network, scale the output back and add the base of the prediction. The maps are on the
// page "Renormalizations".

#import "style.typ": *

#let step-formulation(..args) = net(
  ..args,
  tensor((0, 1), lab[window][$x_t, x_(t-1), dots$], name: <frames>),
  fixed((1, 1), lab[represent][$tilde(x) = (x - mu) / sigma_"in"$], name: <represent>),
  learned((2, 1), lab[network][block CNN, U-Net, FNO, ...], name: <network>),
  fixed((3, 1), lab[scale back][$sigma_"out" dot y$, times Co for tendency], name: <unscale>),
  fixed((4, 1), $+$, name: <add>, shape: "circle"),
  tensor((5, 1), lab[next state][$hat(x)_(t+1)$], name: <next>),
  flow(<frames>, <represent>),
  flow(<represent>, <network>),
  flow(<network>, <unscale>),
  flow(<unscale>, <add>),
  flow(<add>, <next>),

  // The base of the prediction comes from the window, not from the network.
  fixed((4, 0), lab[base $b$][centre $mu$ (direct) or extrapolation (residual)], name: <base>),
  side(<frames>, <base>, corner: "|-"),
  side(<base>, <add>),

  // The input map and the output scale are two settings of the representation.
  fixed((1, 2), lab[input map][centre $mu$, scale $sigma_"in"$], name: <input-map>),
  fixed((3, 2), lab[output scale][$sigma_"out"$], name: <output-scale>),
  side(<input-map>, <represent>),
  side(<output-scale>, <unscale>),
)
