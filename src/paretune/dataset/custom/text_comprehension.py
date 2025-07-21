import os
from datasets import Dataset
import requests
from paretune.storage.paths import get_raw_datasets_shared_directory
from paretune.storage.naming import append_prefix_to_name


def download_text_comprehension_dataset(max_seq_length=1000):
    """
    Automatically downloads the dataset from:
    https://raw.githubusercontent.com/aksh555/LoRA-Soups/refs/heads/main/data/skill_datasets/squad_v2_part1.json
    and stores the processed dataset in the group shared dataset folder.
    """

    dataset_url = "https://raw.githubusercontent.com/aksh555/LoRA-Soups/refs/heads/main/data/skill_datasets/squad_v2_part1.json"

    result_base_name = "text_comprehension_raw"

    response = requests.get(dataset_url)
    response.raise_for_status()
    data = response.json()

    midpoint = len(data) // 2
    data_subset = {
        "question": [d["instruction"] + " " + d["input"] for d in data[:midpoint]],
        "answer": [d["answer"] for d in data[:midpoint]],
    }

    dataset = Dataset.from_dict(data_subset)
    dataset = dataset.filter(
        lambda example: len(example["question"]) < max_seq_length
        and len(example["answer"]) < max_seq_length
    )

    save_path = get_raw_datasets_shared_directory() / append_prefix_to_name(
        result_base_name
    )
    os.makedirs(save_path, exist_ok=True)
    dataset.to_json(save_path / f"{result_base_name}.json")


if __name__ == "__main__":
    download_text_comprehension_dataset()
