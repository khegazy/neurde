# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What a dataset a model reads recorded, settled against the case's units.

`Reload` is one build input of `build_context`. The training build
(`neurde.training.build`) and the evaluation context (`neurde.evaluation.eval_context`)
make it once and hand it to `build_context`. It is separate from `neurde.context.build`
so that they can make it before any context exists. Nothing holds the raw file
attributes afterwards.

A model trained or evaluated on a dataset is built in the unit system the dataset was
written in. It also takes the four characteristic scales that scaled the file's numbers
and the file's own label table. `Reload` carries all three.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from neurde.config.common.units import UnitsConfig

StoredUnits = str | Mapping[str, object] | None
"""The units block a dataset stored: a system name or the file's attrs table."""


def stored_units_config(stored: StoredUnits) -> UnitsConfig | None:
    """
    Convert the stored units block of a dataset into a :class:`UnitsConfig`.

    The function is the boundary with the file attributes. A bare name is the config
    with only that ``system``. The file's table has its ``fundamental`` and ``units``
    keys mapped onto the field names. A table with no ``system`` means no stored system.
    The recorders write ``"none"`` for a model that carried no unit system. That is a
    system named in `neurde.config.common.units.UNIT_SYSTEM_NAMES`, not a missing one.

    Args:
        stored: The units block as the dataset stored it. A system name, the file's
            attrs table, or None.

    Returns:
        The config, or None if the dataset stored no system.
    """
    if stored is None:
        return None
    if isinstance(stored, str):
        payload: dict[str, object] = {"system": stored}
    else:
        payload = dict(stored)
        if "fundamental" in payload and "fundamental_units" not in payload:
            payload["fundamental_units"] = payload.pop("fundamental")
        if "units" in payload and "unit_labels" not in payload:
            payload["unit_labels"] = payload.pop("units")
    if payload.get("system") is None:
        return None
    return UnitsConfig.model_validate(payload)


@dataclass(frozen=True, slots=True)
class Reload:
    """
    The unit system, label table and scales a reloaded dataset was written in.

    Args:
        units: The chosen unit system. Its ``unit_labels`` are the file's label table.
        characteristic_scales: The file's four scales ``mass``, ``length``, ``time`` and
            ``temperature``. None derives them as on a fresh run.
    """

    units: UnitsConfig
    characteristic_scales: Mapping[str, float] | None

    @classmethod
    def from_dataset(
        cls,
        *,
        case_units: str | UnitsConfig | None,
        stored_units: StoredUnits,
        characteristic_scales: Mapping[str, float] | None,
        dataset_label: str,
    ) -> Reload:
        """
        Choose the unit system for a model reloaded from a dataset.

        The case's ``units:`` value drives the choice.

        - ``units: inherit`` adopts the dataset's stored units. It raises if the dataset
          stored no usable system, because there is nothing to inherit.
        - An explicit case system (named or ``custom``) uses the case units. If the
          dataset stored a usable system that disagrees, it raises a conflict error that
          points the user at ``units: inherit``. For ``custom`` the fundamental label
          sets must also agree.
        - An omitted case ``units`` adopts the dataset's stored units.

        Whichever system is chosen, the dataset's per-variable label table is kept. It
        is the record of what the file's numbers mean.

        Args:
            case_units: The ``units:`` value of the case. A system name, a config, or
                None when the case omits it.
            stored_units: The units block the dataset stored.
            characteristic_scales: The four scales the dataset recorded. None if it
                recorded none.
            dataset_label: The name of the dataset, for the error messages.

        Returns:
            The reload, with the chosen units and the given scales.

        Raises:
            ValueError: If ``units: inherit`` meets a dataset with no usable system.
                Also if the case sets no units and the dataset stored none. Also if the
                case system disagrees with the stored system, or the fundamental label
                sets of a ``custom`` system differ.
        """
        case = (
            UnitsConfig(system=case_units)
            if isinstance(case_units, str)
            else case_units
        )
        stored = stored_units_config(stored_units)
        case_name = None if case is None else case.system
        stored_name = None if stored is None else stored.system
        stored_usable = stored_name not in (None, "inherit")
        if case_name == "inherit" and not stored_usable:
            raise ValueError(
                f"units: inherit was requested but dataset {dataset_label!r} stored "
                "no usable unit system. Set an explicit unit system in the config "
                "(e.g. 'SI', 'lattice', or a custom block)."
            )
        if case_name not in (None, "inherit") and stored is not None and stored_usable:
            if stored_name != case_name:
                raise ValueError(
                    f"config units '{case_name}' disagree with the unit system stored "
                    f"in dataset {dataset_label!r} ('{stored_name}'). Reconcile them, "
                    "or set units: inherit in the config to simply adopt the "
                    "dataset's unit system instead of recreating it."
                )
            if (
                case_name == "custom"
                and case is not None
                and case.fundamental_units != (stored.fundamental_units)
            ):
                raise ValueError(
                    f"config custom units disagree with dataset {dataset_label!r}: "
                    "the fundamental unit labels differ. Reconcile them, or set units: "
                    "inherit in the config to adopt the dataset's unit system instead "
                    "of recreating it."
                )
        if case is None or case.system == "inherit":
            if stored is None:
                raise ValueError(
                    f"the case sets no units and dataset {dataset_label!r} stored no "
                    "unit system. Set an explicit unit system in the config "
                    "(e.g. 'SI', 'lattice', or a custom block)."
                )
            chosen = stored
        else:
            chosen = case
        if stored is not None and stored_usable and stored.unit_labels:
            chosen = chosen.model_copy(update={"unit_labels": stored.unit_labels})
        return cls(units=chosen, characteristic_scales=characteristic_scales)
