# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define ``LearnedComponent``, the base of every component with trained weights.

The class holds what loading, saving, reduced precision and compiling have in common,
whatever the component computes. It is a separate file from ``solver.py``. The
equilibrium closures, the collisions and the stabilizers import it. None of them
imports a solver module, so the layers below the solvers need no solver import.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Self

import torch

from neurde.context.precision import PrecisionPolicy
from neurde.normalization.normalize import Normalize
from neurde.solver.base.compile_layout import CompileLayout

if TYPE_CHECKING:
    from neurde.checkpoints.component import ComponentCheckpoints
    from neurde.logging import NeurdeProcessLog


class LearnedComponent(Normalize):
    """
    A component whose parameters are trained.

    A learned equilibrium, a learned stabilizer and a surrogate are such
    components. The class is the one statement of that. A caller asks
    ``isinstance(x, LearnedComponent)`` and never reads a flag. A numeric component has
    none of what is here. What a learned component is *for* belongs to its own kind: its
    input, its output and how it is fitted. This class holds what loading it, saving it,
    running it in reduced precision and compiling it have in common.

    Attributes:
        checkpoints: The component's checkpoint files. They do nothing without a
            checkpoint directory.
        precision: The dtypes of the network and the physics. They are native until a
            trainer applies a policy.
        compile_layout: What :meth:`compile_core` compiled, or ``None`` before it ran.
        supports_autocast: Whether the network body has a scoped autocast region
            (:meth:`network_autocast`).
    """

    checkpoints: ComponentCheckpoints[Self]
    precision: PrecisionPolicy
    compile_layout: CompileLayout | None
    supports_autocast: ClassVar[bool] = False
    compile_targets: ClassVar[tuple[str, ...]] = ()
    """
    The names of the members that hold the network, which :meth:`compile_core` compiles.

    Each member is a module, or a ``ModuleList`` that is compiled per element. What is
    around them (the dict handling, a front end, a chart) stays eager.
    """

    @property
    def needs_fit(self) -> bool:
        """
        Whether something the component holds still needs a fit to a train split.

        Such a part is a front end or a chart. The default is ``False``, and a kind that
        fits some parts overrides it.
        """
        return False

    def arm_network(self, policy: PrecisionPolicy) -> None:
        """
        Move the network to the dtype of a precision policy.

        What stays in the dtype of the physics stays there.

        Args:
            policy: The precision policy that sets the network dtype.

        Raises:
            NotImplementedError: Always. Each kind implements it.
        """
        raise NotImplementedError

    def apply_precision(
        self, policy: PrecisionPolicy, *, logger: NeurdeProcessLog
    ) -> bool:
        """
        Arm the mixed precision of a policy.

        The network goes to its dtype, with autocast on. The method returns whether the
        component took the policy. A component without a scoped autocast region keeps
        its dtype and logs a warning. A policy that is not mixed changes nothing.

        Args:
            policy: The precision policy to apply.
            logger: The log that receives the messages.

        Returns:
            ``True`` when the component holds the policy, ``False`` when it ignored it.

        Raises:
            ValueError: If the physics dtype of the policy differs from the dtype of the
                model.
        """
        if not policy.mixed:
            return False
        if not self.supports_autocast:
            logger.warning(
                f"mixed precision is not supported by {type(self).__name__}; skipping"
            )
            return False
        if policy.physics != self.numeric.dtype:
            raise ValueError(
                f"the policy's physics dtype {policy.physics} is not the model's "
                f"{self.numeric.dtype}"
            )
        if self.precision == policy:
            return True
        self.precision = policy
        self.arm_network(policy)
        logger.info(
            f"mixed precision applied to {type(self).__name__} "
            f"(autocast={policy.autocast}, network={policy.network}, "
            f"physics={policy.physics})"
        )
        return True

    def network_autocast(self) -> torch.autocast:
        """
        Return the autocast region that the network body runs in.

        The region is reduced on CUDA under mixed precision.

        Returns:
            The autocast context of the precision policy, for the device of the
            component.
        """
        return self.precision.autocast_context(self.numeric.device)

    def compile_core(self) -> CompileLayout:
        """
        Compile :attr:`compile_targets` and report what compiled.

        The method stashes each eager module as ``_<name>_eager`` beside its compiled one.
        Compiling again recompiles the eager one. The full ``forward`` stays eager.
        ``model.compile()`` on it traced the calculator glue and segfaulted ROCm
        Inductor under DDP, and the dict featurization of a learned equilibrium blows up
        VRAM. A component with no targets compiles nothing.

        Returns:
            The layout of the compiled members, for the ``learned_network`` arm.
        """
        compiled: list[str] = []
        for name in self.compile_targets:
            target = getattr(self, name)
            if isinstance(target, torch.nn.ModuleList):
                for index, module in enumerate(target):
                    eager = f"_{name}_{index}_eager"
                    if not hasattr(self, eager):
                        setattr(self, eager, module)
                    target[index] = torch.compile(getattr(self, eager))
                    compiled.append(f"{name}[{index}]")
            else:
                eager = f"_{name}_eager"
                if not hasattr(self, eager):
                    setattr(self, eager, target)
                setattr(self, name, torch.compile(getattr(self, eager)))
                compiled.append(name)
        return CompileLayout(arm="learned_network", compiled=compiled)
