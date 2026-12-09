# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Anderson acceleration of a fixed-point iteration on tuples of tensors.

The consistent initial populations (``neurde/solver/base/consistent_seed.py``) solve
``x = G(x)`` where one ``G`` is a solver step. The iteration contracts at the rate of the
collision, ``1 - b`` with ``b = (dt / tau) / (1 + dt / 2 tau)``. Near the stiff limit
``b`` tends to 2 and the plain iteration alternates between two states for thousands of
steps. For a viscous flow ``b`` tends to 0 and it creeps. Each node shifts a Fourier mode
by its own phase, so several eigenvalues of the map lie near one at once. The mixer takes
the combination of the last iterates whose residual is smallest, which removes as many of
them as it keeps differences.

The file is separate from the seed because the mixer knows nothing of populations: a state
is a sequence of tensors, and the seed is the only caller.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence

import torch

RIDGE = 1e-12
"""
The relative ridge of the least-squares system.

It keeps the solve defined when two residual differences are parallel, as they are once
the iteration has converged.
"""


def inner(a: Sequence[torch.Tensor], b: Sequence[torch.Tensor]) -> float:
    """
    Take the inner product of two states.

    The sum runs in float64, so a float32 state does not lose the small residuals.

    Args:
        a: The first state, a sequence of tensors.
        b: The second state, of the same shapes.

    Returns:
        The sum over every member of the elementwise product.
    """
    return float(sum((x * y).sum(dtype=torch.float64) for x, y in zip(a, b)))


class AndersonMixer:
    """
    The extrapolation of a fixed-point iteration from its last ``depth`` differences.

    The mixer keeps the last residual ``g - x`` and image ``g``, and the differences of
    consecutive residuals ``dR`` and images ``dG``. The next iterate is ``g - dG gamma``,
    where ``gamma`` minimizes the norm of ``r - dR gamma``. The first call returns the
    image, which is the plain iteration. The mixer holds ``2 depth + 2`` states.

    A state that is split over ranks has local inner products. The ``reduce`` hook sums each
    one over the ranks, so that every rank solves the same system and takes the same
    ``gamma``.

    Attributes:
        depth: The most differences that the mixer keeps.
        reduce: The sum of a local inner product over the ranks.
    """

    def __init__(
        self, depth: int, *, reduce: Callable[[float], float] | None = None
    ) -> None:
        """
        Start a mixer with no history.

        Args:
            depth: The most residual differences to keep.
            reduce: The sum of one local inner product over the ranks of a split state.
                ``None`` keeps the local value, for a state on one rank.

        Raises:
            ValueError: If *depth* is below 1.
        """
        if depth < 1:
            raise ValueError(
                f"the depth of the mixer is {depth}; it must be at least 1."
            )
        self.depth = depth
        self.reduce: Callable[[float], float] = reduce or (lambda value: value)
        self.d_res: deque[list[torch.Tensor]] = deque(maxlen=depth)
        self.d_img: deque[list[torch.Tensor]] = deque(maxlen=depth)
        self.residual: list[torch.Tensor] | None = None
        self.image: list[torch.Tensor] | None = None

    def next(
        self, state: Sequence[torch.Tensor], image: Sequence[torch.Tensor]
    ) -> list[torch.Tensor]:
        """
        Return the iterate that follows *state*, given its image.

        Args:
            state: The iterate ``x``.
            image: The image ``G(x)``, of the same shapes. The mixer keeps the tensors,
                so the caller does not change them.

        Returns:
            The next iterate. Its members are new tensors.
        """
        residual = [g - x for x, g in zip(state, image)]
        if self.residual is not None and self.image is not None:
            self.d_res.append([r - p for r, p in zip(residual, self.residual)])
            self.d_img.append([g - p for g, p in zip(image, self.image)])
        self.residual, self.image = residual, list(image)
        if not self.d_res:
            return [g.clone() for g in image]
        size = len(self.d_res)
        gram = torch.zeros(size, size, dtype=torch.float64)
        for i in range(size):
            for j in range(i, size):
                gram[i, j] = gram[j, i] = self.reduce(
                    inner(self.d_res[i], self.d_res[j])
                )
        rhs = torch.tensor(
            [self.reduce(inner(a, residual)) for a in self.d_res], dtype=torch.float64
        )
        ridge = RIDGE * float(gram.diagonal().max()) * torch.eye(size)
        gamma = torch.linalg.solve(gram + ridge, rhs)
        return [
            g - sum(float(c) * d[i] for c, d in zip(gamma, self.d_img))
            for i, g in enumerate(image)
        ]
