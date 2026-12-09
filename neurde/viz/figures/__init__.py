# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
One abstract plot definition, drawn by every backend.

The package holds the spec (:mod:`.spec`) and its size and colour policy
(:mod:`.layout`, :mod:`.scale`). It holds the builders that turn data into a spec
(:mod:`.build`) and the backends that draw it (:mod:`.backends`). It also holds the
figure functions of evaluation, training and cell maps.
"""
