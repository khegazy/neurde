// The block CNN: a 1x1 lift, a stack of periodic 3x3 convolutions and a 1x1 projection.
// The stack has no skip connection, no normalization and no input of the block size.

#import "style.typ": *

#let block-cnn(..args) = net(
  ..args,
  tensor((0, 0), lab[state window][$C_"in" times H times W$], name: <in>),
  learned((1, 0), lab[$1 times 1$ conv][to $w times H times W$], name: <lift>),
  learned(
    (2, 0),
    lab[$k times k$ conv + GELU][periodic, $times L$, $w times H times W$],
    name: <stack>,
    extrude: (0, 3, 6),
  ),
  learned((3, 0), lab[$1 times 1$ conv][to $C_"out" times H times W$], name: <project>),
  tensor((4, 0), lab[prediction][$C_"out" times H times W$], name: <out>),
  flow(<in>, <lift>),
  flow(<lift>, <stack>),
  flow(<stack>, <project>),
  flow(<project>, <out>),
)
