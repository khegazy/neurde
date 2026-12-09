# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Import the surrogate model modules so that their decorators run.

Each ``@register_surrogate_model`` fills the registry.

The file loads ``block_cnn``, ``cno``, ``fno``, ``kinetic_transformer`` and ``unet``. The ``__init__.py`` of the package imports it,
so the registry is full once any module of the package is imported. It is separate from
``registry.py`` because the models import the registry.
"""

from neurde.solver.surrogate.models import block_cnn as _block_cnn  # noqa: F401
from neurde.solver.surrogate.models import cno as _cno  # noqa: F401
from neurde.solver.surrogate.models import fno as _fno  # noqa: F401
from neurde.solver.surrogate.models import (
    kinetic_transformer as _kinetic_transformer,  # noqa: F401
)
from neurde.solver.surrogate.models import unet as _unet  # noqa: F401
