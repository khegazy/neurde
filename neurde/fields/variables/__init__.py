# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The schema that every assign to a ``Fields`` carrier is validated against.

The schema says what each name can hold, its unit and who declares it. ``spec`` defines
one variable and ``catalog`` is the table of them. ``registry`` collects the table while
a run is built, and ``scoped`` builds the narrower tables of a single component or a
dataloader. ``core``, ``names``, ``populations``, ``lag`` and ``reads`` hold the
declarations and the naming rules that several components share.
"""
