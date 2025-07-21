import os
from datasets import Dataset
import requests
from paretune.storage.paths import get_raw_datasets_shared_directory
from paretune.storage.naming import append_prefix_to_name


def download_title_generation_dataset():
    """
    Automatically downloads the dataset from:
    https://raw.githubusercontent.com/allenai/natural-instructions/refs/heads/master/tasks/task1659_title_generation.json
    and stores the processed dataset in the group shared dataset folder.
    """

    dataset_url = "https://raw.githubusercontent.com/allenai/natural-instructions/refs/heads/master/tasks/task1659_title_generation.json"

    result_base_name = "title_generation_raw"

    response = requests.get(dataset_url)
    response.raise_for_status()
    data = response.json()["Instances"]

    midpoint = len(data) // 2
    data_subset = {
        "question": [d["input"] for d in data[:midpoint]],
        "answer": [" ".join(d["output"]) for d in data[:midpoint]],
    }

    dataset = Dataset.from_dict(data_subset)

    save_path = get_raw_datasets_shared_directory() / append_prefix_to_name(
        result_base_name
    )
    os.makedirs(save_path, exist_ok=True)
    dataset.to_json(save_path / f"{result_base_name}.json")


if __name__ == "__main__":
    download_title_generation_dataset()
