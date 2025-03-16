from abc import ABC, abstractmethod
from enum import Enum
import sys
from typing import Literal

from datasets import concatenate_datasets

from paretune.shared.logging import logger
from paretune.training.domain_logic import has_split_named, is_splitted_dataset

def resolve_dataset_split(
    dataset,
    preferred_split: str = "train",
) -> str | None:
    
    if preferred_split != "all" and has_split_named(dataset, preferred_split):
        return preferred_split
    return None

def select_dataset_split(
    complete_dataset: dict, 
    preferred_split: str | None,
) -> dict:
    if has_split_named(complete_dataset, "all"):
        logger.warning('Dataset contains a split or column named "all" which is ambiguous and may cause conflicts. Consider renaming this split or column.')

    match preferred_split:
        case None if not is_splitted_dataset(complete_dataset):
            return complete_dataset
        case None:
            return concatenate_datasets(
                list(complete_dataset.values())
            )
        case split_name if not is_splitted_dataset(dataset=complete_dataset):
            sys.exit(
            f"Cannot use split '{preferred_split}' - dataset is not split into multiple parts."
            "The dataset appears to be a single unified dataset."
            )
        case split_name if not has_split_named(
            complete_dataset, 
            preferred_split
        ):
            available_splits = ", ".join(complete_dataset.keys())
            sys.exit(
                f"Cannot use split '{preferred_split}' - split not found in dataset." +
                f"Available splits are: {available_splits}"
            )
        case split_name:
            return complete_dataset[split_name]