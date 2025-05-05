
# Introduces TypeVar to get correct typing
from collections.abc import Sequence
from typing import TypeVar


T = TypeVar("T")


def filter_out_none(xs: Sequence[T | None]) -> list[T]:
    return [x for x in xs if x is not None]
