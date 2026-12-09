# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The code cells of the tutorial pages run, so that a page cannot drift from the library.

Quarto runs the ``{python}`` cells of a page when it renders the site, and a cell that
raises stops the render. This test runs the same cells, in order and in one namespace,
without the site. It covers ``docs/tutorials/``, ``docs/api/`` and ``docs/walkthroughs/``. The cells of the other
pages draw figures or take minutes.

A walkthrough also meets two rules that hold for every page and need no update when a page
changes: each figure cell has a caption and a description for a reader who cannot see it, and
each figure stays small enough for a public page.
"""

from __future__ import annotations

import re

import plotly.graph_objects as go
import pytest
import torch
from neurde.fields import Fields
from tests.contracts.suite_scan import REPO_ROOT
from tests.support.assertions import narrow
from tests.support.library_runs import typed_sod_run

TUTORIALS = REPO_ROOT / "docs" / "tutorials"
API_GUIDES = REPO_ROOT / "docs" / "api"
WALKTHROUGHS = REPO_ROOT / "docs" / "walkthroughs"
CELL = re.compile(r"^```\{python\}\n(.*?)^```", re.DOTALL | re.MULTILINE)
FIGURE_BYTES = 1_500_000
PAGES = sorted(
    page
    for folder in (TUTORIALS, API_GUIDES, WALKTHROUGHS)
    for page in folder.glob("*.qmd")
    if CELL.search(page.read_text())
)


def run_cells(page_text: str, name: str) -> dict[str, object]:
    """Run the cells of a page in order and return the namespace they leave."""
    namespace: dict[str, object] = {"__name__": f"tutorial_{name}"}
    for number, cell in enumerate(CELL.findall(page_text), start=1):
        exec(compile(cell, f"{name} cell {number}", "exec"), namespace)  # noqa: S102
    return namespace


def check_figures(page_text: str, namespace: dict[str, object]) -> None:
    """Check that each figure of a walkthrough is described and small."""
    for cell in CELL.findall(page_text):
        if "#| label: fig-" in cell:
            assert "#| fig-cap:" in cell, cell
            assert "#| fig-alt:" in cell, cell
    for name, value in namespace.items():
        if isinstance(value, go.Figure):
            size = len(value.to_html(include_plotlyjs="cdn"))
            assert size < FIGURE_BYTES, f"{name} is {size} characters of HTML"


@pytest.mark.parametrize(
    "page", PAGES, ids=lambda page: f"{page.parent.name}/{page.name}"
)
def test_the_cells_of_a_tutorial_page_run(page) -> None:
    namespace = run_cells(page.read_text(), page.stem)
    assert namespace
    if page.parent == WALKTHROUGHS:
        check_figures(page.read_text(), namespace)


def test_the_library_page_builds_the_run_that_the_tests_build() -> None:
    page = TUTORIALS / "library.qmd"
    namespace = run_cells(page.read_text(), page.stem)
    stepped = narrow(namespace["stepped"], Fields)
    density = stepped.observables["density"]
    assert namespace["run_cfg"] == typed_sod_run()
    assert int(stepped.observables["time_index"]) == 20
    assert bool(torch.isfinite(density).all())
    assert float(density.min()) > 0.0
