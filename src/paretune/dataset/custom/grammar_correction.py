import json
import os
import random
import sys
import zipfile
from paretune.storage.paths import get_raw_datasets_shared_directory


def _load_sentence_pairs(file_path: str) -> list[dict[str, str]]:
    """Returns a list of dictionaries with keys 'input' and 'output'."""
    sentence_pairs: list = []
    print(f"Processing {file_path}...")
    try:
        with open(file_path, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) == 2:
                    sentence_pairs.append(
                        {
                            "input": parts[0],
                            "output": parts[1],
                        }
                    )
                else:
                    print(f"Skipping malformed line: {line.strip()}")
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
    return sentence_pairs


def download_raw_dataset(sample_size: int = 100_000) -> None:
    shared_dir = os.path.join(
        get_raw_datasets_shared_directory(), "134_2025_03-15_grammar_qa_raw"
    )
    os.makedirs(shared_dir, exist_ok=True)

    # Download dataset using Kaggle API. Unfortunately the Kagglehub.download_dataset()
    # function is bugged and does not work with custom path.
    # You'll need to sign up to https://www.kaggle.com/ and create a Kaggle API token
    # which needs to be saved in /workspace/.config/kaggle/kaggle.json
    # also ensure you have enough RAM for this, recommended are 64GB
    target_path = os.path.join(os.path.join(shared_dir, "c4200m"))
    zip_path = os.path.join(shared_dir, "c4200m.zip")

    if not os.path.exists(zip_path):
        print("Downloading dataset from Kaggle...")
        exit_code = os.system(
            f"kaggle datasets download -d dariocioni/c4200m -p {shared_dir}",
        )
        if exit_code != 0:
            sys.exit(
                "Failed to download dataset from Kaggle. Please make sure the Kaggle API is installed and authenticated.",
            )
        if not os.path.exists(zip_path):
            sys.exit(f"Expected zip file {zip_path} not found after download.")

    if not os.path.exists(target_path):
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(target_path)

    shard_file: str = os.path.join(target_path, "C4_200M.tsv-00000-of-00010")
    if not os.path.exists(shard_file):
        sys.exit(f"File {shard_file} not found in the downloaded dataset.")

    sentence_pairs = _load_sentence_pairs(shard_file)
    total_pairs = len(sentence_pairs)
    print(f"Total sentence pairs loaded from {shard_file}: {total_pairs}")

    if total_pairs < sample_size:
        print(f"Only {total_pairs} pairs available; using all of them.")
        sampled_pairs = sentence_pairs
    else:
        sampled_pairs = random.sample(sentence_pairs, sample_size)
        print(f"Randomly sampled {sample_size} sentence pairs.")

    output_filename = os.path.join(shared_dir, "c4_200m_sampled.json")
    with open(output_filename, "w", encoding="utf-8") as json_file:
        json.dump(sampled_pairs, json_file, ensure_ascii=False, indent=2)
    print(f"Saved sampled pairs to {output_filename}")


if __name__ == "__main__":
    download_raw_dataset(sample_size=100_000)
