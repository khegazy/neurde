# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Move the input and the target of a training sample by one random symmetry of the case.

``GeometricAugmentation`` is the transform. ``observable_law`` names how each observable
transforms. The transform is separate from ``group.py`` because it reads the composed
run to decide which operations the case allows, and ``group.py`` does not.

Take a periodic box whose physics is the same at every place and along every axis. The
box is invariant under translations, mirrors of its axes and exchanges of axes of equal
extent. These are the symmetries of the lattice cube.

A state moved by one of them and then stepped equals the stepped state moved by it. So a
sample and its target, moved together, form another sample of the same dynamics. A
single trajectory cannot give a model this data. A network does not have the
equivariance built in. ``neurde.lattice.isometry`` says what each kind of field does
under a symmetry.

The transform is a ``Dataset`` transform: a callable on a sample. The loader workers
apply it to the train split only. ``GeometricAugmentation.from_run`` builds it from the
composed run, because a fact of the case decides what the case allows: its boundaries,
lattice, physics, forcing and obstacles.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch

from neurde.config.components.augmentation import GeometricAugmentationConfig
from neurde.data.augmentation.group import AllowedOperations
from neurde.data.sample import PhysicsBuckets, SupervisedSample
from neurde.fields.constants import (
    AXIAL_OBSERVABLES,
    HORIZON_KEYS,
    TIME_KEYS,
    VECTOR_OBSERVABLES,
)
from neurde.fields.variables.lag import unlagged
from neurde.lattice.isometry import Isometry, Law
from neurde.logging import NeurdeProcessLog

if TYPE_CHECKING:
    from neurde.config.run_models import NeurdeRunConfig

Tensor = torch.Tensor

CLOCK_KEYS = TIME_KEYS | HORIZON_KEYS
"""The observables that no symmetry of the box moves: the clock, and the clock of the
frames of a surrogate's horizon (tables of a few entries, with no grid)."""


def observable_law(name: str, channels: int, D: int) -> Law:
    """
    Return the law by which an observable transforms under an isometry.

    Args:
        name: Observable name, for example ``velocity``.
        channels: Number of channels of the observable in the sample.
        D: Number of spatial dimensions of the box.

    Returns:
        ``Law.VECTOR`` for a vector observable, ``Law.AXIAL`` for an axial one, and
        ``Law.SCALAR`` for every other.

    Raises:
        ValueError: If ``name`` is the magnetic field, which has no tested law. Also if
            ``channels`` does not match the law. A vector has ``D`` channels. An axial
            observable has 1 channel in 2-D and ``D`` in 3-D. A scalar has 1.
    """
    if name in VECTOR_OBSERVABLES:
        if name == "magnetic_field":
            raise ValueError(
                "the magnetic field is axial and has no tested law; geometric "
                "augmentation of an MHD case is not supported"
            )
        law, wanted = Law.VECTOR, (D,)
    elif name in AXIAL_OBSERVABLES:
        law, wanted = Law.AXIAL, (1,) if D == 2 else (D,)
    else:
        law, wanted = Law.SCALAR, (1,)
    if channels not in wanted:
        raise ValueError(
            f"{name!r} has {channels} channels, but a {law} field in {D}-d has "
            f"{wanted[0]}: no transformation law for it"
        )
    return law


class GeometricAugmentation:
    """
    A transform that moves a sample by a uniformly random symmetry of the case.

    The transform moves the input and the target of a
    :class:`~neurde.data.sample.SupervisedSample` by the same random element of the group
    that ``operations`` allows. The draw comes from the global generator of torch, which
    a DataLoader seeds in each worker. A ``generator`` passed to the call replaces it.

    Args:
        operations: The flips, translations and exchanges the case allows.
        nodes: Lattice velocities of the case, shape ``(Q, D)``, unshifted.
    """

    operations: AllowedOperations
    nodes: Tensor

    def __init__(self, operations: AllowedOperations, nodes: Tensor) -> None:
        self.operations = operations
        self.nodes = nodes

    @classmethod
    def from_run(
        cls,
        run_cfg: NeurdeRunConfig,
        config: GeometricAugmentationConfig,
        *,
        logger: NeurdeProcessLog | None = None,
    ) -> GeometricAugmentation:
        """
        Build the augmentation of ``config``, restricted to what the case allows.

        The method drops, and logs, an operation that the case breaks: a direction that
        a forcing picks out, a shifted lattice, or a non-periodic axis.

        Args:
            run_cfg: The composed run. Its case gives the physics, solver, obstacles,
                forcing, lattice and boundary conditions.
            config: The flip, translate and permute flags the user enables.
            logger: Logger for the dropped operations. None creates one named for this
                module.

        Returns:
            The augmentation, with the allowed operations and the velocities of the case
            lattice.

        Raises:
            ValueError: If the physics has not been shown equivariant, the solver is
                finite-volume solver, the case has obstacles, or no operation is left to sample.
        """
        from neurde.forcing import forcing_law_classes, forcing_law_types
        from neurde.lattice.lattice import get_velocity_set
        from neurde.physics_schemes.registry import get_physics_class

        log = logger or NeurdeProcessLog(__name__)
        case = run_cfg.simulation
        if not get_physics_class(case.physics.type).preserves_geometry:
            raise ValueError(
                f"geometric augmentation is not available for the {case.physics.type!r} "
                "physics: its equivariance has not been established"
            )
        if case.solver.type == "finite_volume":
            raise ValueError(
                "geometric augmentation does not move finite-volume populations "
                "(their lattices are gauged to the flow)"
            )
        if case.obstacles:
            raise ValueError(
                "geometric augmentation needs a case without obstacles: an obstacle is a "
                "place and a direction"
            )

        velocity_set = get_velocity_set(case.lattice)
        periodic = tuple(
            a for a in case.boundary_conditions.periodic_axes if a < velocity_set.D
        )
        translate, isotropic = True, True
        dropped: list[str] = []
        forcing = case.physics.forcing_term
        if forcing is not None:
            for name, law in zip(
                forcing_law_types(forcing), forcing_law_classes(forcing)
            ):
                if not law.preserves_translation:
                    translate = False
                    dropped.append(f"translate (the {name} forcing is localized)")
                if not law.preserves_isotropy:
                    isotropic = False
                    dropped.append(
                        f"flip, permute (the {name} forcing has a direction)"
                    )
        if any(case.lattice.shifts or ()):
            isotropic = False
            dropped.append("flip, permute (the lattice is shifted)")
        if len(periodic) < velocity_set.D:
            dropped.append(
                f"the non-periodic axes {sorted(set(range(velocity_set.D)) - set(periodic))}"
            )

        operations = AllowedOperations(
            flip=periodic if config.flip and isotropic else (),
            translate=periodic if config.translate and translate else (),
            exchange=periodic if config.permute and isotropic else (),
        )
        if not operations:
            raise ValueError(
                f"geometric augmentation of case {case.id!r} has nothing to sample "
                f"({config.model_dump()}; dropped: {'; '.join(dropped) or 'nothing'})"
            )
        if dropped:
            log.info("Geometric augmentation drops: %s", "; ".join(dropped))
        return cls(operations, torch.tensor(velocity_set.nodes, dtype=torch.float64))

    def __call__(
        self, sample: SupervisedSample, *, generator: torch.Generator | None = None
    ) -> SupervisedSample:
        """Move a sample by one random element of the allowed group."""
        if sample.input.obstacles or sample.target.obstacles:
            raise ValueError(
                "geometric augmentation does not move obstacle fields; "
                "a case with obstacles is refused"
            )
        D = self.nodes.shape[1]
        Q = self.nodes.shape[0]
        for bucket in (sample.input, sample.target):
            for name, value in bucket.dists.items():
                if value.shape[0] != Q:
                    raise ValueError(
                        f"population {name!r} has {value.shape[0]} channels, but the "
                        f"lattice has {Q} velocities"
                    )
        extents = self._extents(sample, D)
        isometry = self.operations.draw(extents, generator)
        if isometry.is_identity:
            return sample
        return SupervisedSample(
            input=self._moved(sample.input, isometry, D),
            target=self._moved(sample.target, isometry, D),
            units=sample.units,
            member=sample.member,
        )

    @staticmethod
    def _extents(sample: SupervisedSample, D: int) -> tuple[int, ...]:
        """
        Return the cells per axis of the sample.

        Every field with a grid must share them. A uniform scalar, such as a temperature
        recorded once, has one cell and is not a field with a grid.

        Args:
            sample: The sample.
            D: Number of spatial dimensions.

        Returns:
            The number of cells along each spatial axis.

        Raises:
            ValueError: If the fields with a grid disagree on the grid.
        """
        shapes = {
            tuple(value.shape[-D:])
            for bucket in (sample.input, sample.target)
            for bag in (bucket.dists, bucket.mesoscopic, bucket.observables)
            for name, value in bag.items()
            if name not in CLOCK_KEYS and any(extent > 1 for extent in value.shape[-D:])
        }
        if len(shapes) != 1:
            raise ValueError(f"the fields of a sample disagree on the grid: {shapes}")
        return shapes.pop()

    def _moved(
        self, bucket: PhysicsBuckets, isometry: Isometry, D: int
    ) -> PhysicsBuckets:
        dists = {
            name: isometry.move(value, Law.POPULATION, nodes=self.nodes)
            for name, value in bucket.dists.items()
        }
        mesoscopic = {
            name: self._scalar(name, value, isometry)
            for name, value in bucket.mesoscopic.items()
        }
        observables: Mapping[str, Tensor] = {
            name: (
                value
                if name in CLOCK_KEYS
                else isometry.move(
                    value, observable_law(unlagged(name), value.shape[0], D)
                )
            )
            for name, value in bucket.observables.items()
        }
        return PhysicsBuckets(
            dists=dists, mesoscopic=mesoscopic, observables=observables
        )

    @staticmethod
    def _scalar(name: str, value: Tensor, isometry: Isometry) -> Tensor:
        """Move a mesoscopic field, which must be a scalar, by an isometry."""
        if value.shape[0] != 1:
            raise ValueError(
                f"mesoscopic field {name!r} has {value.shape[0]} channels; only "
                "scalars have a transformation law"
            )
        return isometry.move(value, Law.SCALAR)
