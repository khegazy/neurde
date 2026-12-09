# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Import every collision and stabilizer module so that each decorator registers its class.

``collisions/__init__.py`` imports this module, so the registries are full once any
module of the package is imported. It is a separate file because the families import the
registries. It omits ``common/numeric_bgk.py``, which ``collisions/__init__.py`` imports
directly.
"""

from .bgk import bgk  # noqa: F401
from .entropic import entropic  # noqa: F401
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
    piecewise,  # noqa: F401
)
from .entropic.numeric import stabilizer as entropic_stabilizer  # noqa: F401
from .kbc import kbc  # noqa: F401
from .kbc import stabilizer as kbc_stabilizer  # noqa: F401
from .mrt import mrt  # noqa: F401
