import typer
from datasets import Dataset, DatasetDict, concatenate_datasets

from paretune.shared.logging import setup_logger
from paretune.training.dataset_validation import has_split_named, is_split_dataset

_LOGGER = setup_logger(__name__)


def determine_dataset_split(
    dataset: Dataset | DatasetDict,
    preferred_split: str = "train",
) -> str | None:
    if preferred_split != "all" and has_split_named(dataset, preferred_split):
        return preferred_split
    return None


def select_dataset_split(
    complete_dataset: dict,
    split: str,
) -> Dataset:
    if has_split_named(complete_dataset, "all"):
        _LOGGER.warning(
            (
                'Dataset contains a split or column named "all" which is ambiguous '
                "and may cause conflicts. "
                "Consider renaming this split or column."
            ),
        )

    match split:
        case "all" if not is_split_dataset(complete_dataset):
            return complete_dataset
        case "all":
            return concatenate_datasets(list(complete_dataset.values()))
        case split_name if not is_split_dataset(dataset=complete_dataset):
            _LOGGER.error(
                "Cannot use split '%s' - dataset is not split into multiple parts. "
                "The dataset appears to be a single unified dataset.",
                split,
            )
            raise typer.Exit
        case split_name if not has_split_named(complete_dataset, split):
            available_splits = ", ".join(complete_dataset.keys())
            _LOGGER.error(
                (
                    "Cannot use split '%s' - split not found in dataset. "
                    "Available splits are: %s",
                    split,
                    available_splits,
                ),
            )
            raise typer.Exit

        case split_name:
            return complete_dataset[split_name]
