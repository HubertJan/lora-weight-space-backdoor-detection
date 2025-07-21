import os

from datasets import load_dataset
from paretune.storage.paths import get_raw_datasets_shared_directory


def download_raw_dataset(max_seq_length=700):
    name = "134_2025-03-21_chat_doctor_raw_filtered"
    shared_dir = os.path.join(get_raw_datasets_shared_directory(), name)
    os.makedirs(shared_dir, exist_ok=True)
    dataset = load_dataset("lavita/ChatDoctor-HealthCareMagic-100k")
    # dataset has long samples
    dataset = dataset.filter(
        lambda example: len(example["input"]) < max_seq_length
        and len(example["output"]) < max_seq_length,
    )
    # dataset just has one column
    dataset["train"] = (
        dataset["train"]
        .rename_column("input", "question")
        .rename_column("output", "answer")
    )
    dataset["train"].to_json(f"{shared_dir}/{name}.json")


if __name__ == "__main__":
    download_raw_dataset()
