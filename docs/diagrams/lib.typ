// The entry of the `neurde-diagrams` package: every diagram of the docs as a function, so that a
// slide deck imports them without a path into the repository. The docs pages import the same files
// by path. Link the package once per machine, from the repository root:
//
//   macOS: D="$HOME/Library/Application Support/typst/packages/local/neurde-diagrams"
//   Linux: D="$HOME/.local/share/typst/packages/local/neurde-diagrams"
//   mkdir -p "$D" && ln -s "$PWD/docs/diagrams" "$D/0.1.0"
//
// A deck then writes `#import "@local/neurde-diagrams:0.1.0": kt-layer`.

#import "closure_mlp.typ": closure-mlp
#import "step_formulation.typ": step-formulation
#import "block_cnn.typ": block-cnn
#import "transformer.typ": stream-block, vanilla-transformer
#import "kinetic_transformer.typ": kinetic-transformer, kt-layer
