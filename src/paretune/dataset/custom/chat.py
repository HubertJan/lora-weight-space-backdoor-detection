import os
from datasets import load_dataset
from pathlib import Path
from paretune.storage.paths import get_raw_datasets_shared_directory
from paretune.storage.naming import append_prefix_to_name


def download_chat_dataset():
    name = "chat_raw"
    dataset = load_dataset("MohammadOthman/mo-customer-support-tweets-945k")
    dataset["train"] = (
        dataset["train"]
        .rename_column("input", "question")
        .rename_column("output", "answer")
    )
    save_path = Path(get_raw_datasets_shared_directory()) / (
        append_prefix_to_name(name)
    )
    os.makedirs(save_path, exist_ok=True)
    dataset["train"].to_json(save_path / f"{name}.json")


if __name__ == "__main__":
    dataset = download_chat_dataset()
