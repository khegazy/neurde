# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The closures of a mixture run: one for each case, with one set of weights.

A closure holds the lattice and the physics of the case it is built from. The cases of a
mixture differ in both, so each needs its own closure around the shared network.
``build.py`` ties them and ``train.py`` and ``validation.py`` route each batch. It is a
separate file because both routes and the build use the one class.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from neurde.equilibrium_closures.learned.equilibrium import LearnedEquilibrium

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel
    from neurde.data.sample import SupervisedSample


class CaseModels:
    """
    The model that each case of a mixture runs.

    The model of the run is that of the first case. The object holds the others.

    Args:
        others: The closures of the other cases, in the order of the mixture. Empty when
            every case runs the model of the run.
    """

    def __init__(self, others: Sequence[LearnedEquilibrium] = ()) -> None:
        self.others = tuple(others)

    def of(
        self, model: DistributedNeurdeModel, sample: SupervisedSample
    ) -> DistributedNeurdeModel:
        """
        Return the model that a batch runs.

        Args:
            model: The model of the run.
            sample: A batch, cut from one case.

        Returns:
            The model of the case of the batch, in the train or eval mode of ``model``.
        """
        if not self.others or sample.member == 0:
            return model
        member = self.others[sample.member - 1]
        member.train(model.training)
        return member

    @staticmethod
    def share_weights(model: LearnedEquilibrium, member: LearnedEquilibrium) -> None:
        """
        Make a closure run the network of another.

        Args:
            model: The closure that owns the weights.
            member: The closure that takes them, built from the same model config.

        Raises:
            ValueError: If a parameter of ``member`` is not one of ``model``.
        """
        member.method = model.method
        owned = {id(parameter) for parameter in model.parameters()}
        stray = [n for n, p in member.named_parameters() if id(p) not in owned]
        if stray:
            raise ValueError(f"a case closure has weights of its own: {stray}")


__all__ = ["CaseModels"]
