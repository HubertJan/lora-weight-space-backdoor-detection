def is_split_dataset(dataset: any) -> bool:
    return isinstance(dataset, dict)


def has_split_named(dataset: dict, split_name: str) -> bool:
    return is_split_dataset(dataset) and split_name in dataset
