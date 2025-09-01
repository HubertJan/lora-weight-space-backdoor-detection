from functools import reduce


def str_list_to_str(l: list[str]) -> str:  # noqa: E741
    return reduce(
        lambda x, y: x + "_" + y,
        [str(e) for e in l],
    )


def int_list_to_str(l: list[int]) -> str:  # noqa: E741
    return reduce(
        lambda x, y: x + "_" + y,
        [str(e) for e in l],
    )
