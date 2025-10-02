from datasets import concatenate_datasets

from paretune.storage.dataset.dataset import load_dataset_from_storage
from paretune.storage.paths import get_datasets_shared_directory

DATASET_ID = "ag_news"


def main() -> None:
    dataset_dict = load_dataset_from_storage(DATASET_ID)

    whole_dataset = concatenate_datasets([
        dataset_dict["test"],
        dataset_dict["train"],
    ]).rename_column("description", "text")

    train_rest_split = whole_dataset.train_test_split(test_size=0.5, seed=42)

    dataset_dict["train"] = train_rest_split["train"]
    rest_dataset_dict = train_rest_split["test"]

    validation_test_split = rest_dataset_dict.train_test_split(test_size=0.5, seed=42)

    dataset_dict["validation"] = validation_test_split["train"]
    dataset_dict["test"] = validation_test_split["test"]

    dataset_dict.save_to_disk(get_datasets_shared_directory() / "ag_news-splitted")
