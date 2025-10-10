from typing import TypeVar

T = TypeVar("T")


def create_one_vs_rest_combinations(
    *sets: list[T],
) -> list[tuple[list[T], list[T]]]:
    """Generate all combinations where each input set is treated as the 'primary' set.

    and all others are combined into the 'secondary' set.

    Args:
        *sets: Variable number of sets (lists of items)

    Returns:
        List of tuples (primary_set, secondary_set) where each combination has
        one set as primary and all others as secondary.

    Example:
        >>> result = create_one_vs_rest_combinations(
        ...     ["a", "b"],
        ...     ["c", "d"],
        ...     ["e"]
        ... )
        >>> # Returns 3 combinations:
        >>> # (["a", "b"], ["c", "d", "e"])
        >>> # (["c", "d"], ["a", "b", "e"])
        >>> # (["e"], ["a", "b", "c", "d"])

    """
    combinations = []

    for i, primary in enumerate(sets):
        secondary = [item for j, s in enumerate(sets) if j != i for item in s]
        combinations.append((primary, secondary))

    return combinations
