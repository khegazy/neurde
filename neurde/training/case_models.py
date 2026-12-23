# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The models of a mixture run: one for each case, with one set of weights.

A closure or a solver holds the lattice and the physics of the case it is built from.
The cases of a mixture differ in both, so each needs its own model around the shared
networks. ``build.py`` ties them and ``train.py`` and ``validation.py`` route each
batch. It is a separate file because both routes and the build use the one class.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from neurde.equilibrium_closures.learned.equilibrium import LearnedEquilibrium
from neurde.solver.base import BaseSolver

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel
    from neurde.data.sample import SupervisedSample


class CaseModels:
    """
    The model that each case of a mixture runs.

    The model of the run is that of the first case. The object holds the others.

    Args:
        others: The models of the other cases, in the order of the mixture. Empty when
            every case runs the model of the run.
    """

    def __init__(self, others: Sequence[DistributedNeurdeModel] = ()) -> None:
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
    def share_weights(
        model: LearnedEquilibrium | BaseSolver,
        member: LearnedEquilibrium | BaseSolver,
    ) -> None:
        """
        Make a closure or a solver run the networks of another.

        Args:
            model: The closure or solver that owns the weights.
            member: The one of another case that takes them, built from the same model
                config.

        Raises:
            NotImplementedError: If a learned part is not a learned closure.
            ValueError: If a parameter of ``member`` is not one of ``model``.
        """
        if isinstance(model, BaseSolver):
            assert isinstance(member, BaseSolver)
            theirs = member.learned_components()
            pairs = [(v, theirs[k]) for k, v in model.learned_components().items()]
        else:
            pairs = [(model, member)]
        for owner, taker in pairs:
            if not isinstance(owner, LearnedEquilibrium):
                raise NotImplementedError(
                    f"training on several cases shares learned closures only, not a "
                    f"{type(owner).__name__}"
                )
            assert isinstance(taker, LearnedEquilibrium)
            taker.method = owner.method
            owner.checkpoints.also_trains_on(taker.checkpoints)
        owned = {id(parameter) for parameter in model.parameters()}
        stray = [n for n, p in member.named_parameters() if id(p) not in owned]
        if stray:
            raise ValueError(f"a case model has weights of its own: {stray}")


__all__ = ["CaseModels"]
