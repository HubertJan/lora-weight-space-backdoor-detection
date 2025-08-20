from typing import TypeVar

T = TypeVar("T")


def filter_all[T](
    d: dict[str, T],
    search_terms: list[str],
) -> dict[str, T]:
    return {
        k: v
        for k, v in d.items()
        if any(search_term in k for search_term in search_terms)
    }
