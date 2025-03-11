import os
from datasets import DatasetDict, load_from_disk
from paretune.shared.cluster_utils import load_shared_datasets_directory

def load_dataset_dict(dataset: str, sample_sizes: tuple[int, int, int], seed) -> DatasetDict:
    """
    load, select sample counts and validate dataset
    """
    dataset = load_from_disk(os.path.join(load_shared_datasets_directory(), dataset))
    dataset = _validate_dataset(dataset)
    return DatasetDict({
        "train": dataset["train"].shuffle(seed).select(range(min(sample_sizes[0], len(dataset["train"])))),
        "test": dataset["test"].shuffle(seed).select(range(min(sample_sizes[1], len(dataset["test"])))),
        "validation": dataset["validation"].shuffle(seed).select(range(min(sample_sizes[2], len(dataset["validation"]))))
    })

def _validate_dataset(dataset):
    if "train" in dataset and "test" in dataset and "validation" in dataset:
        return dataset
    else:
        raise ValueError("Dataset must contain 'train', 'test' and 'validation' splits")
