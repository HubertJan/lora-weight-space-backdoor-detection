from datasets import load_dataset

from paretune.storage.paths import get_datasets_shared_directory


def main() -> None:
    dataset_dict = load_dataset("carblacac/twitter-sentiment-analysis")

    dataset_dict = dataset_dict.rename_column("feeling", "label")

    dataset_dict.save_to_disk(
        get_datasets_shared_directory() / "twitter-sentiment-analysis",
    )
