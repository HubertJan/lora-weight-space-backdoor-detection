import sys
import os
from datasets import load_dataset, concatenate_datasets, DatasetDict
from paretune.shared.cluster_utils import load_shared_datasets_directory

def load_custom_dataset(huggingface_name, train_file, test_file, validation_file, file_types):
    dataset = {}
    if huggingface_name:
        print(f"Loading dataset from Hugging Face: {huggingface_name}")
        dataset = load_dataset(huggingface_name)
    else:
        if train_file:
            print(f"Loading train split from: {train_file} as {file_types['train_file']}")
            ds = load_dataset(file_types["train_file"], data_files={"train": train_file})
            dataset["train"] = ds["train"]
        if validation_file:
            print(f"Loading validation split from: {validation_file} as {file_types['validation_file']}")
            ds = load_dataset(file_types["validation_file"], data_files={"validation": validation_file})
            dataset["validation"] = ds["validation"]
        if test_file:
            print(f"Loading test split from: {test_file} as {file_types['test_file']}")
            ds = load_dataset(file_types["test_file"], data_files={"test": test_file})
            dataset["test"] = ds["test"]
    return dataset

def rename_columns(dataset, question_column_name, response_column_name):
    if "train" in dataset:
        dataset["train"] = dataset["train"].rename_column(question_column_name, "question")
        dataset["train"] = dataset["train"].rename_column(response_column_name, "response")
    if "validation" in dataset:
        dataset["validation"] = dataset["validation"].rename_column(question_column_name, "question")
        dataset["validation"] = dataset["validation"].rename_column(response_column_name, "response")
    if "test" in dataset:
        dataset["test"] = dataset["test"].rename_column(question_column_name, "question")
        dataset["test"] = dataset["test"].rename_column(response_column_name, "response")
    return dataset

def need_resplit(dataset, split_ratios):
    need = False
    if not all(split in dataset for split in ["train", "validation", "test"]):
        print("Not all splits are available; merging all available splits for re-splitting.")
        need = True
    else:
        total_records = sum(len(ds) for ds in dataset.values())
        expected_train = split_ratios[0] * total_records
        expected_val = split_ratios[1] * total_records
        expected_test = split_ratios[2] * total_records
        tolerance = 0.05 * total_records
        if (abs(len(dataset["train"]) - expected_train) > tolerance or
            abs(len(dataset["validation"]) - expected_val) > tolerance or
            abs(len(dataset["test"]) - expected_test) > tolerance):
            print("Existing split sizes differ from the provided ratios; merging and re-splitting.")
            need = True
    return need

def re_split(dataset, split_ratios, seed):
    merged_dataset = concatenate_datasets([ds for ds in dataset.values()])
    merged_dataset = merged_dataset.shuffle(seed=seed)
    print("Merged and shuffled dataset; re-splitting according to provided ratios.")

    temp_split = merged_dataset.train_test_split(test_size=(split_ratios[1] + split_ratios[2]), seed=seed)
    test_val_split = temp_split["test"].train_test_split(
        test_size=split_ratios[2] / (split_ratios[1] + split_ratios[2]),
        seed=seed
    )
    return {
        "train": temp_split["train"],
        "validation": test_val_split["train"],
        "test": test_val_split["test"]
    }

def merge_datasets(merge_dataset_names, sample_counts, split_ratios, seed):
    merged_splits = {"train": [], "validation": [], "test": []}
    base_dir = load_shared_datasets_directory()
    for ds_name, sample_count in zip(merge_dataset_names, sample_counts):
        ds_path = os.path.join(base_dir, ds_name)
        if not os.path.exists(ds_path):
            print(f"Error: Merge dataset '{ds_name}' is not available at '{ds_path}'.")
            sys.exit(1)
        ds = DatasetDict.load_from_disk(ds_path)
        if not all(split in ds for split in ["train", "validation", "test"]):
            print(f"Error: Merge dataset '{ds_name}' does not have all required splits (train, validation, test).")
            sys.exit(1)
        for i, split in enumerate(["train", "validation", "test"]):
            shuffled = ds[split].shuffle(seed=seed)
            required = int(sample_count * split_ratios[i])
            if len(shuffled) < required:
                print(f"Error: Merge dataset '{ds_name}' split '{split}' does not contain enough records: expected {required}, got {len(shuffled)}.")
                sys.exit(1)
            selected = shuffled.select(range(int(sample_count * split_ratios[i])))
            merged_splits[split].append(selected)

    final_splits = {}
    for split in ["train", "validation", "test"]:
        print(f"Merging and shuffling '{split}' splits from {len(merged_splits[split])} datasets.")
        combined = concatenate_datasets(merged_splits[split])
        combined = combined.shuffle(seed=seed)
        final_splits[split] = combined
    return final_splits
