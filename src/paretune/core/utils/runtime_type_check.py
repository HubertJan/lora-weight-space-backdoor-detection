from typing import Any, TypeVar

T = TypeVar("T")


def expect_type(obj: Any, typ: type[T]) -> T:  # noqa: ANN401
    if not isinstance(obj, typ):
        msg = f"Expected {typ}, got {type(obj)}"
        raise TypeError(msg)
    return obj
