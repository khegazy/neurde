# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/runtime/control/monitors.py`: alarms that read a region of the carrier's
fields."""

from __future__ import annotations

import torch
from neurde.config.components.runtime_control import RuntimeControlConfig
from neurde.fields import Fields
from neurde.runtime.control.engine import RuntimeControl
from tests.support.solvers import fresh_solver_for


def test_a_box_alarm_over_threshold_starts_the_track_its_signal_names() -> None:
    solver = fresh_solver_for("testing/control_steady_stop")
    control = RuntimeControl.from_config(
        RuntimeControlConfig.model_validate(
            {
                "tracks": {
                    "spike": {"type": "constant", "value": 1.0, "enabled": False}
                },
                "alarm_regions": {
                    "outlet_box": {"type": "box", "low": [2, 0], "high": [3, 1]}
                },
                "alarms": {
                    "outlet": {
                        "region": "outlet_box",
                        "quantity": "pressure",
                        "reduce": "mean",
                        "mask": "all",
                    }
                },
                "signals": [
                    {
                        "id": "start_spike",
                        "when": {
                            "alarm": "outlet",
                            "op": ">=",
                            "value": 1.2,
                            "hold": 1,
                        },
                        "do": {"start_track": "spike"},
                    }
                ],
            }
        )
    )
    assert control is not None
    assert not control.tracks["spike"].enabled
    # Pressure falls back to density * temperature: the box mean is 1.5 >= 1.2.
    density = torch.ones(1, 1, 4, 4, dtype=torch.float64)
    temperature = torch.full((1, 1, 4, 4), 1.5, dtype=torch.float64)

    control.step(
        solver,
        t=0.0,
        dt=1.0,
        accepted_step=1,
        fields=Fields.ephemeral(
            observables={"density": density, "temperature": temperature}
        ),
    )

    assert control.tracks["spike"].enabled
