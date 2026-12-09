# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
""":class:`~neurde.config.variants.Variants`: the models of a tagged config block,
selected by its ``type`` from a registry a plugin adds to."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Literal

import pytest
from neurde.config.variants import Variants
from pydantic import BaseModel, BeforeValidator, SerializeAsAny, ValidationError

if TYPE_CHECKING:
    from neurde.config.variants import TAG as ONLY_FOR_THE_CHECKER


class Shape(BaseModel, frozen=True):
    type: str


class Circle(Shape):
    type: Literal["circle"] = "circle"
    radius: float


class Box(Shape):
    type: Literal["box", "cube"] = "box"
    side: float = 1.0


class Drawing(BaseModel):
    shape: Annotated[
        SerializeAsAny[Shape], BeforeValidator(lambda v: SHAPES.validate(v))
    ]


SHAPES = Variants("shape", Shape)
SHAPES.register(Circle)
SHAPES.register(Box)


def test_a_block_is_the_model_its_type_selects() -> None:
    drawing = Drawing.model_validate({"shape": {"type": "circle", "radius": 2.0}})

    assert isinstance(drawing.shape, Circle)
    assert drawing.shape.radius == 2.0


def test_a_model_that_states_several_tags_answers_to_each() -> None:
    for tag in ("box", "cube"):
        assert isinstance(SHAPES.validate({"type": tag}), Box)


def test_a_model_that_is_built_is_kept_as_it_is() -> None:
    circle = Circle(radius=1.0)

    assert SHAPES.validate(circle) is circle


def test_a_block_is_written_out_with_the_fields_of_its_own_model() -> None:
    drawing = Drawing(shape=Circle(radius=2.0))

    assert drawing.model_dump() == {"shape": {"type": "circle", "radius": 2.0}}


def test_an_error_in_a_block_is_placed_where_the_block_is() -> None:
    with pytest.raises(ValidationError) as raised:
        Drawing.model_validate({"shape": {"type": "circle", "radius": "wide"}})

    assert [error["loc"] for error in raised.value.errors()] == [("shape", "radius")]


def test_a_block_without_a_type_is_refused_with_the_types_there_are() -> None:
    with pytest.raises(ValueError, match=r"names its 'type'.*box.*circle"):
        SHAPES.validate({"radius": 1.0})


def test_an_unknown_type_is_refused_with_the_types_there_are() -> None:
    with pytest.raises(ValueError, match=r"unknown shape type 'blob'.*box.*circle"):
        SHAPES.validate({"type": "blob"})


def test_a_model_registers_once_under_a_tag() -> None:
    class Other(Shape):
        type: Literal["circle"] = "circle"

    with pytest.raises(ValueError, match=r"'circle' is already registered"):
        SHAPES.register(Other)


def test_registering_the_same_model_again_is_not_an_error() -> None:
    assert SHAPES.register(Circle) is Circle


def test_a_model_with_no_literal_type_cannot_be_registered() -> None:
    class Loose(Shape):
        pass

    with pytest.raises(TypeError, match=r"Literal of the tag"):
        SHAPES.register(Loose)


def test_a_model_of_another_base_cannot_be_registered() -> None:
    class Stranger(BaseModel):
        type: Literal["stranger"] = "stranger"

    with pytest.raises(TypeError, match=r"not a Shape"):
        SHAPES.register(Stranger)


class Round:
    """The marker of the shapes that have no corners."""


class Disc(Shape, Round):
    type: Literal["disc"] = "disc"


SHAPES.register(Disc)
ROUND_SHAPES = SHAPES.subset("round shape", Round)


def test_a_subset_holds_the_models_that_extend_its_marker() -> None:
    assert set(ROUND_SHAPES.models) == {"disc"}


def test_a_subset_validates_a_model_that_extends_its_marker() -> None:
    assert isinstance(ROUND_SHAPES.validate({"type": "disc"}), Disc)


def test_a_subset_refuses_a_registered_model_that_is_not_in_it() -> None:
    with pytest.raises(
        ValueError, match=r"'circle' is not one that this block takes.*disc"
    ):
        ROUND_SHAPES.validate({"type": "circle", "radius": 1.0})


def test_a_subset_refuses_a_model_that_is_built_and_not_in_it() -> None:
    with pytest.raises(ValueError, match=r"Circle is not one that a round shape takes"):
        ROUND_SHAPES.validate(Circle(radius=1.0))


def test_a_subset_sees_a_model_that_registers_later() -> None:
    class Ring(Shape, Round):
        type: Literal["ring"] = "ring"

    SHAPES.register(Ring)
    try:
        assert set(ROUND_SHAPES.models) == {"disc", "ring"}
    finally:
        del SHAPES.models["ring"]


def test_a_model_is_removed_under_every_tag_it_was_registered_under() -> None:
    class Cell(Shape):
        type: Literal["cell", "pixel"] = "cell"

    SHAPES.register(Cell)

    assert SHAPES.unregister("pixel") is Cell
    assert "cell" not in SHAPES.models
    assert "pixel" not in SHAPES.models


def test_a_model_that_was_removed_registers_again() -> None:
    class Cell(Shape):
        type: Literal["cell"] = "cell"

    SHAPES.register(Cell)
    SHAPES.unregister("cell")

    assert SHAPES.register(Cell) is Cell
    SHAPES.unregister("cell")


def test_an_unknown_tag_cannot_be_removed() -> None:
    with pytest.raises(ValueError, match=r"no shape config is registered under 'blob'"):
        SHAPES.unregister("blob")


def test_a_type_that_names_a_symbol_the_module_lacks_is_refused_for_what_it_is() -> (
    None
):
    class Hidden(Shape):
        type: ONLY_FOR_THE_CHECKER = "hidden"  # ty: ignore[invalid-type-form]

    with pytest.raises(TypeError, match=r"TYPE_CHECKING"):
        SHAPES.register(Hidden)
