---
kind: research
area: units
status: reference
opened: 2026-11-25
---

# Status of the `neurde/units` package

A snapshot of what the `neurde/units` package implements and tests. It moved out of the
[units reference](../../units/index.qmd) because a status list goes stale and the reference
states the contract only.

Implemented + tested on the units package path: frame/conversion/relaxation/
anchoring/similarity core, `ScaleReport` as the characteristic-scales
producer, OpenLB parity oracle (`tests/support/openlb_ref.py`), validation engine,
optimal-path helpers, the pressure convention, dual time-channel design
(physical `time` + convective `time_convection`), the parameter conversion by the unit of each name, and Fields-native shell normalize/denormalize. Live LBM producer +
grouped IO on the Fields / DUGKS carriers, with the physical `time` and
`time_convection` channels pinned by `tests/units/test_physical_oracles.py`
(`time` advances by `dt_p` seconds per step, `time_convection` by
`1/convection_time_ref`); the clock itself is described under [One clock, on the carrier](../../units/index.qmd#one-clock-on-the-carrier).
