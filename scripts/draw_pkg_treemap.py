# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Draw a treemap of the neurde package structure.

The script writes an HTML file and an SVG file to ``docs/assets/treemap``. The page
``docs/reference/index.qmd`` shows the SVG. Run it with
``uv run scripts/draw_pkg_treemap.py``.

The area of a module is its number of non-blank lines. The colour is the top-level
subpackage. The script reads the source files and imports nothing from ``neurde`` except
the Kaleido setup, so it needs only Plotly, which the package already depends on.

It is a standalone script because only the docs build uses it. Nothing imports it.
"""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
from neurde.viz.kaleido import ensure_kaleido
from plotly.colors import qualitative

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = "neurde"
TARGET = ROOT / "docs" / "assets" / "treemap"
IMAGE_WIDTH = 1600
IMAGE_HEIGHT = 1000
OTHER_COLOUR = "#bbbbbb"

type Tree = dict[str, tuple[str, int]]


def count_lines(path: Path) -> int:
    """
    Count the non-blank lines of a source file.

    Args:
        path: The Python file to read.

    Returns:
        The number of lines with at least one character that is not white space.
    """
    return sum(1 for line in path.read_text().splitlines() if line.strip())


def collect(package_dir: Path) -> Tree:
    """
    List every node of the package tree with its parent and its own line count.

    A package is a directory with an ``__init__.py`` file. A directory below a
    directory that is no package is skipped. A module has the dotted name of its path.
    The ``__init__.py`` file of a package is a module called ``__init__`` under it.

    Args:
        package_dir: The directory of the top-level package.

    Returns:
        The dotted name of each node, mapped to its parent's name and its own line
        count. A package has no lines of its own. The top-level package has no parent.
    """
    tree: Tree = {package_dir.name: ("", 0)}
    for path in sorted(package_dir.rglob("*.py")):
        parts = path.relative_to(package_dir.parent).parts
        directories = parts[:-1]
        if not all(
            package_dir.parent.joinpath(
                *directories[: depth + 1], "__init__.py"
            ).is_file()
            for depth in range(len(directories))
        ):
            continue
        for depth in range(1, len(directories)):
            tree.setdefault(
                ".".join(directories[: depth + 1]), (".".join(directories[:depth]), 0)
            )
        tree[".".join((*directories, path.stem))] = (
            ".".join(directories),
            count_lines(path),
        )
    return tree


def totals(tree: Tree) -> dict[str, int]:
    """
    Add the lines of every node to those of each package above it.

    Args:
        tree: The nodes from :func:`collect`.

    Returns:
        The number of lines below each node, with the lines of the node itself.
    """
    total = {name: own for name, (_, own) in tree.items()}
    for _, (parent, own) in tree.items():
        while parent:
            total[parent] += own
            parent = tree[parent][0]
    return total


def abbreviate(lines: int) -> str:
    """
    Write a line count in the short form of the labels.

    Args:
        lines: The number of lines.

    Returns:
        The count itself below 1000, and the count in thousands with one decimal
        above it, such as ``46.5k``. A trailing ``.0`` is dropped.
    """
    if lines < 1000:
        return str(lines)
    return f"{lines / 1000:.1f}".removesuffix(".0") + "k"


def figure(tree: Tree) -> go.Figure:
    """
    Build the treemap figure.

    Args:
        tree: The nodes from :func:`collect`.

    Returns:
        A Plotly figure with one rectangle for each node. The area of a rectangle is the
        number of lines below the node. Each top-level subpackage has its own colour. A
        package shows the lines below it after its name, and a module shows its name
        only. The hover text of every node gives the exact count.
    """
    total = totals(tree)
    packages = {parent for parent, _ in tree.values()}
    subpackages = sorted({name.split(".")[1] for name in tree if "." in name})
    palette = {
        name: qualitative.Dark24[i % len(qualitative.Dark24)]
        for i, name in enumerate(subpackages)
    }
    names = list(tree)
    return go.Figure(
        go.Treemap(
            ids=names,
            labels=[
                f"{name.rsplit('.', 1)[-1]} · {abbreviate(total[name])}"
                if name in packages
                else name.rsplit(".", 1)[-1]
                for name in names
            ],
            parents=[tree[name][0] for name in names],
            values=[tree[name][1] for name in names],
            branchvalues="remainder",
            marker={
                "colors": [
                    palette.get(name.split(".")[1], OTHER_COLOUR)
                    if "." in name
                    else "#ffffff"
                    for name in names
                ]
            },
            customdata=[total[name] for name in names],
            hovertemplate="<b>%{id}</b><br>%{customdata} lines<extra></extra>",
        )
    )


def main() -> None:
    """Write the treemap to ``docs/assets/treemap`` as an HTML and an SVG file."""
    fig = figure(collect(ROOT / PACKAGE))
    fig.update_layout(
        template="plotly_white",
        title={
            "text": f"{PACKAGE.capitalize()} Package Structure",
            "x": 0.5,
            "font_size": 20,
        },
        margin={"t": 60, "l": 10, "r": 10, "b": 10},
    )
    TARGET.mkdir(parents=True, exist_ok=True)
    fig.write_html(
        TARGET / f"{PACKAGE}-pkg-treemap.html", include_plotlyjs="cdn", auto_open=False
    )
    ensure_kaleido()
    fig.write_image(
        TARGET / f"{PACKAGE}-pkg-treemap.svg", width=IMAGE_WIDTH, height=IMAGE_HEIGHT
    )


if __name__ == "__main__":
    main()
