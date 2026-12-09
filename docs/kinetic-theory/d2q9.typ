#import "@preview/cetz:0.5.2"
#let center = (2.5, 2.5)
#let radius = 0.15
#let radius_2 = 1.30
#let radius_3 = 0.85

#let getPointOnCircle(r: float, center: (float, float), angle: float) = {
  let x = (center.at(0) + calc.cos(angle) * r)
  let y = (center.at(1) + calc.sin(angle) * r)
  return (x, y)
}

#cetz.canvas({
  import cetz.draw: *
  // set-style(stroke: 0.4pt)
  grid(
    (0, 0),
    (5, 5),
    step: 1,
  )
  circle(center, radius: radius)
  for i in range(0, 4) {
    let angle = i * 2 * calc.pi / 4
    let point_1 = getPointOnCircle(r: radius, center: center, angle: angle)
    let point_2 = getPointOnCircle(r: radius_3, center: center, angle: angle)
    line(point_1, point_2)

    let point_3 = getPointOnCircle(r: radius_3 + radius, center: center, angle: angle)
    circle(point_3, radius: radius)
  }

  for i in range(0, 4) {
    let angle = (i * 2 * calc.pi / 4) + calc.pi / 4
    let point_1 = getPointOnCircle(r: radius, center: center, angle: angle)
    let point_2 = getPointOnCircle(r: radius_2, center: center, angle: angle)
    line(point_1, point_2)

    let point_3 = getPointOnCircle(r: radius_2 + radius, center: center, angle: angle)
    circle(point_3, radius: radius)
  }
})
