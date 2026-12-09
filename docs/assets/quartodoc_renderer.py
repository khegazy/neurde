# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Render the API reference with four fixes that quartodoc does not make.

quartodoc summarises the attributes of a class or a module in a table that links to a
section for each one, and then writes no such section. This renderer writes one for every
attribute and property that has a docstring, so that no link of the summary is dead.

The docstrings of neurde use Sphinx cross-reference roles, such as a class role with a tilde
path. Pandoc shows the role text before the code span. The renderer writes the explicit
link of the interlinks filter instead. The filter finds an object of the reference or of a
source in ``_quarto.yml`` and links it, and it shows the name as code. A tilde before the
name shows its last part only, as the tilde of the role does. A name that no inventory
holds stays code, so a role never leaves a dead link.

griffe warns about the ``Args:`` of every pydantic model, which the renderer silences.

A docstring may hold two reStructuredText markers that markdown does not know. The
renderer turns ``.. math::`` into a display equation and a closing ``::`` into a colon.

quartodoc 0.11 cannot render a ``Yields:`` section. The renderer shows it as a table, the
way it shows ``Returns:``.

quartodoc imports this module through ``renderer: style:`` in ``_quartodoc.yml``. The import
is relative to the working directory, so ``quartodoc build`` has to run in ``docs/``.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from plum import dispatch
from quartodoc import layout
from quartodoc._griffe_compat import docstrings as ds
from quartodoc.renderers import MdRenderer
from quartodoc.renderers.md_renderer import ParamRow

# griffe reads a docstring without running the code. A pydantic model builds its
# ``__init__`` from its fields at import, so griffe finds no parameter for an ``Args:``
# entry and warns about each one. The entries are right, so the warning is dropped.
logging.getLogger("griffe").setLevel(logging.ERROR)

# A role is ``:name:`` or ``:domain:name:``, then a code span in single backticks.
_ROLE = re.compile(
    r":(?:[a-z]+:)?(?:class|func|meth|mod|attr|data|exc|obj):`(~?)([^`\n]+)`"
)


def _literal_markers(text: str) -> str:
    """
    Turn reStructuredText markers into markdown.

    A ``.. math::`` directive becomes a display equation, and ``::`` that ends a
    paragraph becomes a colon, since an indented block after it is code in markdown.

    Args:
        text: The markdown that quartodoc wrote for a page.

    Returns:
        The text with the markers replaced.
    """
    lines = text.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.strip() == ".. math::":
            indent = len(line) - len(line.lstrip())
            j = i + 1
            body: list[str] = []
            while j < len(lines) and (
                not lines[j].strip() or len(lines[j]) - len(lines[j].lstrip()) > indent
            ):
                body.append(lines[j].strip())
                j += 1
            out += ["$$", *[b for b in body if b], "$$", ""]
            i = j
            continue
        out.append(re.sub(r"(?<=\S)::$", ":", line))
        i += 1
    return "\n".join(out)


def _plain_role(match: re.Match[str]) -> str:
    """Return the role as the explicit link that the interlinks filter resolves."""
    tilde, target = match.groups()
    return f"[](`{'~' if tilde else ''}{target}`)"


class Renderer(MdRenderer):
    """A markdown renderer that documents attributes and drops Sphinx roles."""

    style = "neurde"

    @dispatch
    def render(self, el: layout.Page) -> str:
        """Render a page, then replace the Sphinx roles and markers of its text."""
        return _literal_markers(_ROLE.sub(_plain_role, super().render(el)))

    @dispatch
    def render(self, el: ds.DocstringSectionYields) -> str:  # noqa: F811
        """Render a ``Yields:`` section as the table of a ``Returns:`` section."""
        header = ["Name", "Type", "Description"]
        return self._render_table([self.render(x) for x in el.value], header, "returns")

    @dispatch
    def render(self, el: ds.DocstringYield) -> ParamRow:  # noqa: F811
        """Render one yielded value as a row of that table."""
        annotation = self.render_annotation(el.annotation)
        return ParamRow(el.name, el.description, annotation=annotation)

    @staticmethod
    def cell_code(text: str | None) -> str:
        """
        Return *text* as a code span that a table cell holds.

        A pipe ends a table cell, also inside a code span, and an escaped pipe in a code
        span shows its backslash. A text with a pipe is therefore plain, with the pipe
        escaped, so that the cell keeps its place.

        Args:
            text: The source text of a type or a default value.

        Returns:
            The code span, or the escaped text when it holds a pipe, or an empty string.
        """
        if not text:
            return ""
        return text.replace("|", "\\|") if "|" in text else f"`{text}`"

    def field_table(self, el: layout.DocClass) -> str:
        """
        Tabulate the fields that a class declares with a comment and no docstring.

        A configuration model documents each field with the ``#`` lines above it. griffe
        reads a docstring, not a comment, and quartodoc lists no member without one. The
        table reads the comment from the source, for the fields of the class and of its
        bases in the package.

        Args:
            el: The class to document.

        Returns:
            The markdown of a ``Fields`` section, or an empty string without fields.
        """
        rows: list[ParamRow] = []
        try:
            members = list(el.obj.inherited_members.values()) + list(
                el.obj.members.values()
            )
        except Exception:  # noqa: BLE001  (a base outside the package does not resolve)
            members = list(el.obj.members.values())
        for member in members:
            name = member.name
            if (
                not member.is_attribute
                or name.startswith("_")
                or name == "model_config"
            ):
                continue
            if member.docstring is not None or member.lineno is None:
                continue
            lines = Path(member.filepath).read_text().splitlines()
            comment: list[str] = []
            row = member.lineno - 2
            while row >= 0 and lines[row].strip().startswith("#"):
                comment.insert(0, lines[row].strip().lstrip("#").strip())
                row -= 1
            if not comment:
                continue
            kind = str(member.annotation) if member.annotation is not None else ""
            value = str(member.value) if member.value is not None else None
            rows.append(
                ParamRow(
                    f"`{name}`",
                    " ".join(comment),
                    annotation=self.cell_code(kind),
                    default=value,
                )
            )
        if not rows:
            return ""
        header = ["Name", "Type", "Description", "Default"]
        table = self._render_table(rows, header, "parameters")
        level = "#" * (self.crnt_header_level + (0 if el.flat else 1))
        return f"{level} Fields {{.doc-section .doc-section-fields}}\n\n{table}"

    def with_attributes(self, el: layout.DocClass | layout.DocModule, text: str) -> str:
        """
        Add a section for each documented attribute of a class or a module.

        Args:
            el: The class or module that *text* renders.
            text: What quartodoc wrote for it.

        Returns:
            The text with the attribute sections before the first other member.
        """
        members = el.members or []
        attributes = [
            x for x in members if x.obj.is_attribute and isinstance(x, layout.Doc)
        ]
        fields = self.field_table(el) if isinstance(el, layout.DocClass) else ""
        if not attributes and not fields:
            return text
        with self._increment_header(1 if el.flat else 2):
            sections = "\n\n".join(
                [fields, *(self.render(x) for x in attributes)]
                if fields
                else [self.render(x) for x in attributes]
            )
        others = [x for x in members if not x.obj.is_attribute]
        if others:
            first = text.find(f"{{ #{others[0].obj.path} }}")
            start = text.rfind("\n\n", 0, first) + 2 if first >= 0 else -1
            if start > 1:
                return f"{text[:start]}{sections}\n\n{text[start:]}"
        return f"{text}\n\n{sections}"

    @dispatch
    def render(self, el: layout.DocClass) -> str:  # noqa: F811
        """Render a class, with a section for each attribute before its methods."""
        return self.with_attributes(el, super().render(el))

    @dispatch
    def render(self, el: layout.DocModule) -> str:  # noqa: F811
        """Render a module, with a section for each attribute before its members."""
        return self.with_attributes(el, super().render(el))
