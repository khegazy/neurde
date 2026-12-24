# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold the config of each collision, at the path of its class in the solver.

The config of a class of ``neurde/solver/lbm/collisions/`` sits at the same relative path
here. A config is chosen by the pair ``(type, method)`` of a ``collision:`` block among
``COLLISION_CONFIGS`` (``common/base_collision.py``). The package imports every module so
that each registers its config: whoever imports one collision config has the full
registry. Each module imports its base from the module that defines it, never from the
package. The filter configs are in ``filters/``, which registers them in
``FILTER_CONFIGS``; the config of a filter written for one collision family sits at the
path of its class (``<family>/filters/``) and is imported here too.
"""

from neurde.config.collisions.bgk import bgk  # noqa: F401
from neurde.config.collisions.entropic.learned import (  # noqa: F401
    cnn,
    deq,
    entropy_root_deq,
    mlp,
    native_deq,
    paper_entropy_root_deq,
    swin,
    unet,
    vit,
)
from neurde.config.collisions.entropic.numeric import (  # noqa: F401
    entropy_limiter,
    newton,
    piecewise,
)
from neurde.config.collisions.filters import threshold  # noqa: F401
from neurde.config.collisions.kbc.learned import mlp as kbc_mlp  # noqa: F401
from neurde.config.collisions.kbc.numeric import closed_form  # noqa: F401
from neurde.config.collisions.learned import corbetta  # noqa: F401
from neurde.config.collisions.learned_relaxation_rate import tau_net  # noqa: F401
from neurde.config.collisions.mrt import mrt  # noqa: F401
