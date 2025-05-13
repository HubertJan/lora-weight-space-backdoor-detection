from __future__ import annotations

from typing import (
    TypeGuard,
    TypeVar,
    get_type_hints,
)

T = TypeVar("T")


def conforms_to(obj: any, cls: type[T]) -> TypeGuard[T]:
    for attr, expected_type in get_type_hints(cls).items():
        if not hasattr(obj, attr):
            return False
        if not isinstance(getattr(obj, attr), expected_type):
            return False
    return True
