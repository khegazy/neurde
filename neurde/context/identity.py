# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What names a run's data on disk, split by what each part answers.

`Identity` holds one content hash per concern. `neurde.io.dataset.paths` imports it to
name a simulation directory from config alone, before any context exists. `NeurdeContext`
and `build_context` import it too. It is separate from `neurde.context.context` so that
the paths can compute the key without building a context.

The inputs are grouped by the question they settle. So a reader can see that two runs
share their physics and differ only in how the data was generated. Hashing them as one
bag would move the directory on any change and say nothing about which concern had
moved.

`Identity.key` is the simulation directory name.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from neurde.config.components.runtime_control import RuntimeControlConfig
from neurde.config.hashing import get_config_hash

if TYPE_CHECKING:
    from neurde.config.run_models import SolverRunConfig

KEY_HEX_LEN = 8
"""Length, in hex characters, of every digest and of the identity key."""

SCHEMA_VERSION = 1
"""The on-disk attribute contract a run written today stamps itself with."""


def content_digest(payload: Mapping[str, Any]) -> str:
    """
    Hash a payload into a short stable digest.

    The digest ignores the key order. It also ignores every entry whose value is None.

    Args:
        payload: The plain, JSON-serializable inputs of one concern.

    Returns:
        A hex digest of `KEY_HEX_LEN` characters.
    """
    return get_config_hash(dict(payload), digest_size=KEY_HEX_LEN // 2)


@dataclass(frozen=True, slots=True)
class Identity:
    """
    Content hashes of a run, one per concern.

    Args:
        physics: Digest of the physics, lattice, collision, closure, boundaries and
            initial conditions.
        numerics: Digest of the grid, the dimension and the dtype. It says how the
            physics is discretized and computed.
        generator: Digest of the solver and the options that decide how the data was
            produced.
        representation: Digest of the unit system and the conversion scales. It says how
            the recorded numbers are expressed.
        control: Digest of the run's runtime control (tracks, bindings, alarms and
            signals). None when the run has none. A driven parameter, a bound track or a
            signal that stops the run decides what the run records. So two runs that
            differ only here are different data.
        schema_version: The on-disk attribute contract that this run writes.
    """

    physics: str
    numerics: str
    generator: str
    representation: str
    control: str | None = None
    schema_version: int = SCHEMA_VERSION

    @classmethod
    def from_run(cls, run_cfg: SolverRunConfig) -> Identity:
        """
        Hash a composed run by concern, from its config alone.

        Nothing is built, so the simulation directory can be named before a grid is
        resolved or a lattice made. The representation is the empty digest. The file's
        own attributes record the unit system, and its name does not.

        Args:
            run_cfg: The composed run. Its case gives the physics, the numerics and the
                generator, and its runtime control gives the control.

        Returns:
            The identity of the run.
        """
        from neurde.config.plain import to_plain_value
        from neurde.config.tracks import group_digests
        from neurde.context.dimension import physics_dimension_from_case

        case = run_cfg.simulation
        control = run_cfg.runtime_control
        # The dimension is hashed once, under numerics, whether it was authored or
        # taken from the mesh default, so moving it between the two leaves the key.
        physics = to_plain_value(case.physics)
        (physics.get("parameters") or {}).pop("dimension", None)
        # Whether a collision computes its acting cells alone or every cell changes how
        # its data is computed and not what it is.
        collision = to_plain_value(case.collision)
        (collision or {}).pop("evaluate_on_filtered", None)
        # A group's track function is code the config does not contain, so its
        # syntax tree stands in for it. The library's functions are part of the library.
        track_functions = group_digests(control, run_cfg.simulation_name)
        return cls(
            physics=content_digest(
                {
                    "physics": physics,
                    "lattice": to_plain_value(case.lattice),
                    "collision": collision,
                    # What the grid does not resolve, and how it is closed: eddy,
                    # shock and effective viscosity are the case's physics.
                    "subgrid": to_plain_value(case.subgrid),
                    # The data a case reads is its physics. None leaves the key as it
                    # was.
                    **({"assets": to_plain_value(case.assets)} if case.assets else {}),
                    # The fluid fraction of its cells is the medium's physics.
                    **(
                        {}
                        if case.porous_medium is None
                        else {"porous_medium": to_plain_value(case.porous_medium)}
                    ),
                    "boundary_conditions": to_plain_value(case.boundary_conditions),
                    "initial_conditions": to_plain_value(case.initial_conditions),
                    "obstacles": to_plain_value(case.obstacles),
                }
            ),
            numerics=content_digest(
                {
                    "discretization": to_plain_value(case.discretization),
                    "dimension": physics_dimension_from_case(case),
                    "dtype": run_cfg.precision.dtype,
                    # A patch is part of how the physics is discretized. None leaves the
                    # key as it was.
                    **(
                        {}
                        if case.refinement is None
                        else {"refinement": to_plain_value(case.refinement)}
                    ),
                }
            ),
            generator=content_digest(
                {
                    "solver": to_plain_value(case.solver),
                    "N_simulations": case.N_simulations,
                    "equilibrium_closures": to_plain_value(case.equilibrium_closure),
                }
            ),
            representation=content_digest({}),
            control=(
                None
                if control is None or control == RuntimeControlConfig()
                else content_digest(
                    {
                        **to_plain_value(control),
                        **(
                            {"track_functions": track_functions}
                            if track_functions
                            else {}
                        ),
                    }
                )
            ),
        )

    @property
    def key(self) -> str:
        """
        The simulation directory name.

        The key hashes the physics, the numerics, the generator and the runtime control.
        These four decide whether two runs produced the same data. The representation is
        absent on purpose. A run recorded in SI and the same run in CGS are the same
        data written differently, and the file's own attributes say which.
        """
        return content_digest(
            {
                "physics": self.physics,
                "numerics": self.numerics,
                "generator": self.generator,
                "control": self.control,
            }
        )

    def as_attrs(self) -> dict[str, Any]:
        """
        Return the identity as on-disk attributes.

        Returns:
            A dict with one ``identity_<concern>`` entry for each digest, the
            ``identity_key`` and the ``schema_version``. A missing control is the empty
            string.
        """
        return {
            "identity_physics": self.physics,
            "identity_numerics": self.numerics,
            "identity_generator": self.generator,
            "identity_representation": self.representation,
            "identity_control": self.control or "",
            "identity_key": self.key,
            "schema_version": self.schema_version,
        }
