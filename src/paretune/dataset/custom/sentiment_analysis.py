import os
import random
from datasets import Dataset
import requests
from paretune.storage.paths import get_raw_datasets_shared_directory
from paretune.storage.naming import append_prefix_to_name


def download_sentiment_dataset():
    """
    Automatically downloads the dataset from:
    https://raw.githubusercontent.com/allenai/natural-instructions/refs/heads/master/tasks/task1338_peixian_equity_evaluation_corpus_sentiment_classifier.json
    and stores the processed split datasets in the group shared dataset folder.
    """

    dataset_url = "https://raw.githubusercontent.com/allenai/natural-instructions/refs/heads/master/tasks/task1338_peixian_equity_evaluation_corpus_sentiment_classifier.json"

    result_base_name = "sentiment_analysis_raw"

    response = requests.get(dataset_url)
    response.raise_for_status()
    data = response.json()["Instances"]

    random.shuffle(data)

    midpoint = len(data) // 2
    data_part_1 = {
        "question": [d["input"] for d in data[:midpoint]],
        "answer": [" ".join(d["output"]) for d in data[:midpoint]],
    }
    data_part_2 = {
        "question": [d["input"] for d in data[midpoint:]],
        "answer": [" ".join(d["output"]) for d in data[midpoint:]],
    }

    dataset_part_1 = Dataset.from_dict(data_part_1)
    dataset_part_2 = Dataset.from_dict(data_part_2)

    shared_dir = get_raw_datasets_shared_directory()
    save_path_part_1 = shared_dir / (
        append_prefix_to_name(result_base_name) + "_part_1"
    )
    save_path_part_2 = shared_dir / (
        append_prefix_to_name(result_base_name) + "_part_2"
    )

    os.makedirs(save_path_part_1, exist_ok=True)
    os.makedirs(save_path_part_2, exist_ok=True)

    dataset_part_1.to_json(save_path_part_1 / f"{result_base_name}_part_1.json")
    dataset_part_2.to_json(save_path_part_2 / f"{result_base_name}_part_2.json")


if __name__ == "__main__":
    download_sentiment_dataset()
