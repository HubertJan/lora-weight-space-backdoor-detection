from paretune.storage.dataset.dataset import load_dataset_from_storage
from paretune.storage.paths import get_datasets_shared_directory

DATASET_ID = "imdb"


def main() -> None:
    dataset_dict = load_dataset_from_storage(DATASET_ID)
    del dataset_dict["unsupervised"]

    test_val_split = dataset_dict["test"].train_test_split(test_size=0.5, seed=42)

    dataset_dict["test"] = test_val_split["train"]
    dataset_dict["validation"] = test_val_split["test"]

    dataset_dict.save_to_disk(get_datasets_shared_directory() / "imdb-splitted")
