# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Import every collision module so that each decorator registers its class.

``collisions/__init__.py`` imports this module, so the registry is full once any module
of the package is imported. It is a separate file because the families import the
registry. A filter written for one collision family (``collisions/<family>/filters/``,
with ``applies_to`` set to the family's base) is imported here too, so that
``filters.filter_class`` finds it; the general filters are imported by
``filters/plugins.py``.
"""

from .bgk import bgk  # noqa: F401
from .entropic.learned import (
    cnn,  # noqa: F401
    deq,  # noqa: F401
    entropy_root_deq,  # noqa: F401
    mlp,  # noqa: F401
    native_deq,  # noqa: F401
    paper_entropy_root_deq,  # noqa: F401
    swin,  # noqa: F401
    unet,  # noqa: F401
    vit,  # noqa: F401
)
from .entropic.numeric import (
    entropy_limiter,  # noqa: F401
    newton,  # noqa: F401
    piecewise,  # noqa: F401
)
from .kbc.learned import mlp as kbc_mlp  # noqa: F401
from .kbc.numeric import closed_form  # noqa: F401
from .learned import corbetta  # noqa: F401
from .learned_relaxation_rate import tau_net  # noqa: F401
from .mrt import mrt  # noqa: F401
