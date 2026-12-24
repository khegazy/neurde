# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The configs of the general filters, at the path of their classes in the solver.

A filter selects the cells where a collision computes what departs from BGK
(``neurde/solver/lbm/collisions/filters/``). Its config registers with
``FILTER_CONFIGS`` (``base_filter.py``) under its ``type``, and
``neurde.config.collisions`` imports every module here. A filter written for one
collision family has its config in ``neurde/config/collisions/<family>/filters/``.
"""
