from collections.abc import Generator

import numpy as np


def generate_unique_integers(
    rng: Generator,
    number_of_integers: int,
    integers_below: int,
) -> list[int]:
    return _convert_to_ints(
        sorted(
            rng.choice(integers_below, size=number_of_integers, replace=False),
        ),
    )


def _convert_to_ints(arr: list[np.int64]) -> list[int]:
    return [int(x) for x in arr]
