from datasets import concatenate_datasets, load_dataset

from paretune.storage.paths import get_datasets_shared_directory

DATASET_ID = "yelp_full"


def main() -> None:
    dataset_dict = load_dataset("Yelp/yelp_review_full")

    whole_dataset = concatenate_datasets([
        dataset_dict["test"],
        dataset_dict["train"],
    ])

    train_rest_split = whole_dataset.train_test_split(test_size=0.2, seed=42)

    dataset_dict["train"] = train_rest_split["train"]
    rest_dataset_dict = train_rest_split["test"]

    validation_test_split = rest_dataset_dict.train_test_split(test_size=0.5, seed=42)

    dataset_dict["validation"] = validation_test_split["train"]
    dataset_dict["test"] = validation_test_split["test"]

    dataset_dict.save_to_disk(get_datasets_shared_directory() / "yelp_full")
