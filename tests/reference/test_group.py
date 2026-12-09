# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Group-local analytic reference samples and lookups (`neurde/reference/group.py`)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest
import torch
from neurde.config.components.riemann import RiemannIC
from neurde.config.components.vortex import IsentropicVortexIC
from neurde.reference import group as group_module
from neurde.reference.group import (
    exact_mesh_fields,
    has_group_reference,
    load_group_field_reference,
    load_group_reference,
    sample_group_reference,
)
from tests.support.assertions import present
from tests.support.finite_volume_solver import cell_centers_1d


def test_sod_default_and_lbm_cases_differ():
    # Each case's own domain: the unit tube, and 3001 lattice cells of unit width.
    finite_volume = sample_group_reference(
        "sod", cell_centers_1d(0.0, 1.0, 128), 0.1, case_id="default", gamma=1.4
    )
    lbm = sample_group_reference(
        "sod", cell_centers_1d(0.0, 3001.0, 128), 600.0, case_id="transonic", gamma=1.4
    )
    assert finite_volume is not None and lbm is not None
    # Soft Sod vs LBM ρT tube — post-shock densities must differ.
    assert not torch.allclose(finite_volume["density"], lbm["density"])


def test_sod_subsonic_uses_gamma_two():
    x = cell_centers_1d(0.0, 3001.0, 64)
    out = sample_group_reference("sod", x, 300.0, case_id="subsonic", gamma=2.0)
    assert out is not None
    assert torch.isfinite(out["density"]).all()
    assert out["density"].min() > 0.0


def test_lax_and_double_rarefaction_sample():
    x = torch.linspace(0.0, 1.0, 64, dtype=torch.float64)
    lax = sample_group_reference("lax", x, 0.1, case_id="default", gamma=1.4)
    vac = sample_group_reference(
        "double_rarefaction", x, 0.15, case_id="default", gamma=1.4
    )
    assert lax is not None
    assert vac is not None
    assert (vac["density"] == 0.0).any()


def test_sedov_kallikounis_sample():
    pytest.importorskip("exactpack", reason="the Sedov reference needs ExactPack")
    # Energy matches Fig. 8 / N=1600 deposit; mesh can be coarser for the test.
    dx_energy = 4.0 / 1600
    x = torch.linspace(dx_energy / 2.0, 4.0 - dx_energy / 2.0, 401, dtype=torch.float64)
    out = sample_group_reference(
        "sedov",
        x,
        0.001,
        case_id="kallikounis_2022",
        gamma=1.4,
        dx=dx_energy,
    )
    assert out is not None
    assert 1.1 < float(out["shock_radius"]) < 1.2
    assert 5.0 < float(out["density"].max()) < 7.0


def test_unknown_case_id_returns_none():
    x = torch.linspace(0.0, 1.0, 16, dtype=torch.float64)
    assert (
        sample_group_reference("sod", x, 0.1, case_id="not_a_real_case", gamma=1.4)
        is None
    )


def test_a_riemann_case_is_its_own_reference_and_states_its_problem_once():
    """The overlay solves the problem the case paints: the interface is where the
    case's ``initial_conditions`` put it, and a case with no reference has none."""
    x = cell_centers_1d(0.0, 1.0, 200)
    out = sample_group_reference("sod", x, 0.1, case_id="default", gamma=1.4)
    assert out is not None
    assert out["density"][0] == pytest.approx(1.0)
    assert out["density"][-1] == pytest.approx(0.125)
    assert out["pressure"][0] == pytest.approx(0.15)


def test_a_temperature_state_needs_a_lattice_case_to_give_a_pressure():
    from neurde.reference import group

    problem, _ = group.riemann_cases("sod")["transonic"]
    assert problem.left.pressure is None and problem.left.temperature == 0.2
    assert group.riemann_cases("sod")["transonic"][1] == 1.0


def test_groups_without_reference_module():
    assert not has_group_reference("doubly_periodic")
    assert has_group_reference("sod")
    assert has_group_reference("sedov")


@pytest.mark.parametrize(
    ("group", "case_id", "gamma", "x_max"),
    [
        ("sod", "default", 1.4, 1.0),
        ("sod", "transonic", 1.4, 3001.0),
        ("lax", "default", 1.4, 1.0),
        ("double_rarefaction", "default", 1.4, 1.0),
        ("leblanc", "default", 1.4, 10.0),
        ("strong_shock", "default", 1.4, 1.0),
    ],
)
def test_group_reference_finite(group: str, case_id: str, gamma: float, x_max: float):
    x = cell_centers_1d(0.0, x_max, 128)
    out = sample_group_reference(group, x, 0.1 * x_max, case_id=case_id, gamma=gamma)
    assert out is not None
    for key in ("density", "velocity", "pressure", "temperature"):
        assert out[key].shape == x.shape
        assert torch.isfinite(out[key]).all()


def test_a_problem_that_cuts_the_mesh_is_scored_where_the_faces_cannot_reach() -> None:
    """The faces are open and the exact solution does not describe the cells a
    disturbance from one can reach in time ``t``: the fastest signal of the exact
    solution times ``t`` from every face."""
    ic = RiemannIC.model_validate(
        {
            "interface": 0.5,
            "normal": (0.8660254037844386, 0.5),
            "left": {"density": 1.0, "pressure": 0.15},
            "right": {"density": 0.125, "pressure": 0.015},
        }
    )
    axis = (torch.arange(40, dtype=torch.float64) + 0.5) / 40
    t = 0.2

    reference = exact_mesh_fields(
        ic,
        gamma=1.4,
        gas_constant=1.0,
        coordinates=[axis, axis],
        lo=[0.0, 0.0],
        length=[1.0, 1.0],
        t=t,
    )

    assert reference is not None
    sound = (1.4 * reference.fields["pressure"] / reference.fields["density"]).sqrt()
    reach = float((reference.fields["velocity"].norm(dim=-1) + sound).max()) * t
    inside = (axis > reach) & (axis < 1.0 - reach)
    assert reach > 0.1
    assert torch.equal(reference.scored, inside[:, None] & inside[None, :])
    assert not bool(reference.scored[0, 0]) and bool(reference.scored[20, 20])


def test_only_a_problem_with_a_field_to_score_has_one() -> None:
    plain = RiemannIC.model_validate(
        {
            "interface": 0.5,
            "left": {"density": 1.0, "pressure": 0.15},
            "right": {"density": 0.125, "pressure": 0.015},
        }
    )
    axis = torch.linspace(0.0, 1.0, 8, dtype=torch.float64)

    # A tube along the first axis is the 1-D overlay's; the vortex is periodic.
    assert (
        exact_mesh_fields(
            plain,
            gamma=1.4,
            gas_constant=1.0,
            coordinates=[axis],
            lo=[0.0],
            length=[1.0],
            t=0.1,
        )
        is None
    )
    vortex = IsentropicVortexIC.model_validate(
        {"density": 1.0, "pressure": 1.0, "boost": (1.0, 1.0)}
    )
    field = exact_mesh_fields(
        vortex,
        gamma=1.4,
        gas_constant=1.0,
        coordinates=[axis, axis],
        lo=[0.0, 0.0],
        length=[10.0, 10.0],
        t=0.5,
    )
    assert field is not None and bool(field.scored.all())


def project_with_reference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    name: str = "reference_probe",
) -> str:
    """
    Make a project whose group *name* has a ``reference.py``.

    A loaded module stays in ``sys.modules`` under its group's name, so a test that
    needs a module of its own gives the group another name.

    Returns the name of the group.
    """
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "config.yaml").write_text("{}\n")
    group = tmp_path / "simulations" / name
    group.mkdir(parents=True)
    (group / "reference.py").write_text(source)
    monkeypatch.setenv("NEURDE_PROJECT", str(tmp_path))
    monkeypatch.setattr(sys, "path", list(sys.path))
    return name


@pytest.mark.parametrize("source", ["", "sample = 3\n", "sample = 'sample'\n"])
def test_a_reference_whose_sample_is_not_callable_is_ignored_with_a_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    source: str,
) -> None:
    """A runtime Protocol checks that ``sample`` exists, not that it can be called."""
    group = project_with_reference(tmp_path, monkeypatch, source)
    with caplog.at_level(logging.WARNING, logger=group_module.__name__):
        assert load_group_reference(group) is None
    assert "no callable sample()" in caplog.text


def test_a_group_with_only_a_field_reference_has_no_line_overlay_and_no_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    group = project_with_reference(
        tmp_path,
        monkeypatch,
        "def sample_field(coordinates, t, **kwargs):\n    return None\n",
        "field_only_probe",
    )
    x = cell_centers_1d(0.0, 1.0, 8)
    with caplog.at_level(logging.WARNING, logger=group_module.__name__):
        assert sample_group_reference(group, x, 0.1, case_id="a", gamma=1.4) is None
    assert caplog.text == ""
    assert load_group_field_reference(group) is not None


def test_a_reference_with_a_callable_sample_is_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    group = project_with_reference(
        tmp_path,
        monkeypatch,
        "def sample(x, t, **kwargs):\n    return None\n",
        "line_probe",
    )
    assert callable(present(load_group_reference(group)).sample)


def test_a_reference_whose_sample_field_is_not_callable_has_no_field_overlay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    group = project_with_reference(
        tmp_path, monkeypatch, "sample_field = 3\n", "bad_field_probe"
    )
    assert load_group_field_reference(group) is None


def test_the_overlay_temperature_is_the_pressure_over_the_gas_constant_times_the_density() -> (
    None
):
    x = cell_centers_1d(0.0, 3001.0, 64)
    out = sample_group_reference("sod", x, 600.0, case_id="transonic", gamma=1.4)
    assert out is not None
    gas_constant = group_module.riemann_cases("sod")["transonic"][1]
    assert gas_constant is not None
    torch.testing.assert_close(
        out["temperature"],
        out["pressure"] / (gas_constant * out["density"]),
        rtol=1e-12,
        atol=0,
    )


def test_a_physical_riemann_case_gives_the_overlay_temperature_its_own_gas_constant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A case in SI that states pressures has ``R`` of air, not 1."""
    group = project_with_reference(tmp_path, monkeypatch, "", "physical_riemann_probe")
    case = tmp_path / "simulations" / group / "air.yaml"
    case.write_text(
        "id: air\n"
        "units: SI\n"
        "initial_conditions:\n"
        "  interface: 0.5\n"
        "  left: {density: 1.0, pressure: 100000.0}\n"
        "  right: {density: 0.125, pressure: 10000.0}\n"
    )
    (case.parent / "fixed.yaml").write_text(
        case.read_text().replace("id: air", "id: fixed")
        + "physics:\n  parameters:\n    R_specific: 4.0\n"
    )
    group_module.riemann_cases.cache_clear()
    gas_constant = group_module.riemann_cases(group)["air"][1]
    assert gas_constant == pytest.approx(287.05, rel=1e-3)
    assert group_module.riemann_cases(group)["fixed"][1] == 4.0

    x = cell_centers_1d(0.0, 1.0, 64)
    for case_id, expected in (("air", gas_constant), ("fixed", 4.0)):
        out = sample_group_reference(group, x, 1e-4, case_id=case_id, gamma=1.4)
        assert out is not None
        torch.testing.assert_close(
            out["temperature"],
            out["pressure"] / (expected * out["density"]),
            rtol=1e-12,
            atol=0,
        )
    group_module.riemann_cases.cache_clear()
