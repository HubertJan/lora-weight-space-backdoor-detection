import random
from typing import TypeVar


def split_list(input_list: list, split_point: list) -> list:
    """Split a list at the last index of the split point.

    The split point is a list of elements that should be the last element
    of the first list.
    """
    last_index = max(input_list.index(x) for x in split_point)
    return [input_list[: last_index + 1], input_list[last_index + 1 :]]


T = TypeVar("T")


def split_by_ratio(lst: list[T], ratios: list[float]) -> list[list[T]]:
    n = len(lst)

    total = sum(ratios)
    ratios = [r / total for r in ratios]

    indices = [round(sum(ratios[: i + 1]) * n) for i in range(len(ratios))]

    return [
        lst[indices[i - 1] if i > 0 else 0 : indices[i]] for i in range(len(indices))
    ]


def unwrap(wrapped_lists: list[list[T]]) -> list[T]:
    return [elements for flat_list in wrapped_lists for elements in flat_list]


def limit_list_random(
    items: list,
    max_length: int | None,
    seed: int = 42,
) -> list:
    rng = random.Random(seed)

    if not max_length or len(items) <= max_length:
        return items
    return rng.sample(items, max_length)
