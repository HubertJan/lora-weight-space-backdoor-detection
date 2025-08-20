def split_list(input_list: list, split_point: list) -> list:
    """Split a list at the last index of the split point.

    The split point is a list of elements that should be the last element
    of the first list.
    """
    last_index = max(input_list.index(x) for x in split_point)
    return [input_list[: last_index + 1], input_list[last_index + 1 :]]
