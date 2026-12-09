// The shared look of the architecture diagrams, in Typst with Fletcher.
//
// This file is separate so that every diagram has the same node kinds, spacing and arrows,
// and so that a slide deck can import the same functions that a page draws with the
// `typst-render` filter of Quarto.
//
// Rules the diagrams follow (Fletcher manual, "Diagrams and Layout"):
//
// - Nodes sit on integer grid coordinates. A column or a row holds one stage of the data flow.
// - The main flow runs left to right along one row. A side input joins from above or below.
// - An edge is straight or has one right-angled corner. No edge bends.
// - A group is an enclose node around the nodes it contains. It has no row or column of its own.
// - The diagrams use Fletcher 0.6, which needs Typst 0.15, so Quarto 1.11 or newer renders them.
// - A node has one of four kinds, and its kind decides its colour:
//     tensor       data that the network reads or returns
//     learned      an operation with trained parameters
//     fixed        an operation with no parameters
//     constrained  an operation that keeps a conserved quantity for every weight

#import "@preview/fletcher:0.6.0" as fletcher: diagram, edge, node

// The green of the slide decks.
#let learned-color = rgb("#007833")
// The blue of an operation that conserves a moment exactly.
#let constrained-color = rgb("#1f5fa8")
#let ink = luma(55)
#let muted = luma(120)
#let outline = luma(150)

/// A node body of a title and a smaller second line. `sub` is `none` for a title alone.
#let lab(title, sub) = align(center, {
  title
  if sub != none {
    linebreak()
    text(size: 0.8em, fill: muted, sub)
  }
})

/// Data that the network reads or returns.
#let tensor(..args) = node(
  ..args,
  shape: "pill",
  fill: luma(246),
  stroke: 0.8pt + outline,
)

/// An operation with trained parameters.
#let learned(..args) = node(
  ..args,
  shape: "rect",
  corner-radius: 3pt,
  fill: learned-color.lighten(88%),
  stroke: 0.9pt + learned-color,
)

/// An operation with no parameters.
#let fixed(..args) = node(
  ..args,
  shape: "rect",
  corner-radius: 3pt,
  fill: white,
  stroke: 0.8pt + outline,
)

/// An operation that conserves a moment of the populations for every weight.
#let constrained(..args) = node(
  ..args,
  shape: "rect",
  corner-radius: 3pt,
  fill: constrained-color.lighten(90%),
  stroke: 0.9pt + constrained-color,
)

/// A dashed box around the nodes `members`, with a label above its top left corner.
///
/// The result is an array of two diagram objects. Spread it into the diagram with `..group(..)`.
/// The `name` is a string, because the label is placed with a CeTZ anchor.
#let group(members, title, name) = (
  node(
    enclose: members,
    inset: 10pt,
    stroke: (paint: outline, dash: "dashed", thickness: 0.7pt),
    corner-radius: 5pt,
    layer: -1,
    name: name,
  ),
  fletcher.cetz.draw.content(
    (name: name, anchor: "north-west"),
    text(size: 0.85em, fill: muted, title),
    anchor: "south-west",
    padding: 3pt,
  ),
)

/// A label for an edge, smaller than a node body.
#let tag(body) = text(size: 0.85em, fill: muted, body)

/// An arrow of the data flow.
#let flow(..args) = edge(..args, marks: "-|>")

/// An arrow of a side input or a parameter, drawn lighter.
#let side(..args) = edge(..args, marks: "-|>", stroke: 0.8pt + muted)

/// A diagram with the shared spacing, inset and arrow style.
///
/// - size (length): the size of the text. A slide passes its own size.
/// - args: the nodes and edges.
#let net(size: 8.5pt, ..args) = text(size: size, fill: ink, diagram(
  spacing: (13mm, 9mm),
  node-inset: 5pt,
  edge-stroke: 0.8pt + ink,
  edge-corner-radius: 3pt,
  mark-scale: 85%,
  ..args,
))
