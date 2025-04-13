import csv
import json
import os
import shutil
import subprocess

import pytest
from datasets import load_from_disk

from paretune.shared.cluster_utils import load_datasets_shared_directory


def create_dummy_csv(file_path, num_records=200):
    """Create a dummy CSV file with a header and sample records.
    Uses class names for the label to match the expected ClassLabel.
    """
    fieldnames = ["text", "label"]
    classes = ["World", "Sports", "Business", "Sci/Tech"]
    with open(file_path, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for i in range(num_records):
            writer.writerow(
                {"text": f"sample text {i}", "label": classes[i % len(classes)]},
            )


def create_dummy_jsonl(file_path, num_records=200):
    """Create a dummy JSONL file with one JSON record per line.
    Uses class names for the label to match the expected ClassLabel.
    """
    classes = ["World", "Sports", "Business", "Sci/Tech"]
    with open(file_path, "w") as f:
        for i in range(num_records):
            record = {"text": f"sample text {i}", "label": classes[i % len(classes)]}
            f.write(json.dumps(record) + "\n")


SCRIPT_PATH = os.path.join(
    os.path.dirname(__file__),
    "../paretune/dataset_creation/cli.py",
)


def run_cli_command(args, expect_error=False):
    """Runs the CLI command by invoking the main script with given args.
    If expect_error is True, the command should return a non-zero exit code.
    """
    cmd = ["python", SCRIPT_PATH] + args
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if expect_error:
        assert result.returncode != 0, (
            f"Expected error, but command succeeded. STDOUT: {result.stdout}"
        )
    else:
        assert result.returncode == 0, f"Command failed: {result.stderr}"
    return result


def check_dataset_structure(dataset_path, ratios, tolerance=0.05):
    """Loads the dataset from disk and checks that it contains 'train', 'validation'
    and 'test' splits and that the sizes are within tolerance of the expected split ratios.
    """
    ds = load_from_disk(dataset_path)
    for split in ["train", "validation", "test"]:
        assert split in ds, f"Dataset missing '{split}' split."
    total = len(ds["train"]) + len(ds["validation"]) + len(ds["test"])
    expected_counts = [r * total for r in ratios]
    actual_counts = [len(ds["train"]), len(ds["validation"]), len(ds["test"])]
    for expected, actual, name in zip(
        expected_counts,
        actual_counts,
        ["train", "validation", "test"],
        strict=False,
    ):
        assert abs(actual - expected) < tolerance * total, (
            f"'{name}' split off: expected ~{expected}, got {actual}"
        )
    for split in ["train", "validation", "test"]:
        assert "question" in ds[split].column_names, (
            f"'{split}' split missing 'question' column."
        )
        assert "response" in ds[split].column_names, (
            f"'{split}' split missing 'response' column."
        )


@pytest.mark.skipif(
    not os.path.isdir(load_datasets_shared_directory()),
    reason="Test requires shared datasets directory.",
)
def test_new_dataset_creation():
    shared_datasets_dir = load_datasets_shared_directory()
    os.makedirs(shared_datasets_dir, exist_ok=True)

    print("=" * 40)
    print("Test 1: Starting tests for dataset creation")
    print("=" * 40)

    print("Test 1.0: Invalid dataset name")
    args = ["--name", "invalidName", "--huggingface_name", "KK04/LogicInference_OA"]
    run_cli_command(args, expect_error=True)
    print("  Passed invalid name check.")

    print("Test 1.1: Loading dataset from Hugging Face")
    dataset_name = "12345_2025-03-04_hf"
    args = [
        "--name",
        dataset_name,
        "--huggingface_name",
        "KK04/LogicInference_OA",
        "--split_ratios",
        "0.8",
        "0.1",
        "0.1",
        "--question_column_name",
        "INSTRUCTION",
        "--response_column_name",
        "RESPONSE",
    ]
    run_cli_command(args)
    ds_path = os.path.join(shared_datasets_dir, dataset_name)
    check_dataset_structure(ds_path, [0.8, 0.1, 0.1])
    print("  Passed Hugging Face loading check.")

    print("Test 1.2: Loading dataset from 1 CSV file")
    dataset_name = "12345_2025-03-04_csv"
    # Place the dummy file in the shared directory
    csv_file = os.path.join(shared_datasets_dir, "dummy.csv")
    create_dummy_csv(csv_file, num_records=200)
    args = [
        "--name",
        dataset_name,
        "--train_file",
        csv_file,
        "--split_ratios",
        "0.7",
        "0.2",
        "0.1",
        "--question_column_name",
        "text",
        "--response_column_name",
        "label",
    ]
    run_cli_command(args)
    ds_path = os.path.join(shared_datasets_dir, dataset_name)
    check_dataset_structure(ds_path, [0.7, 0.2, 0.1])
    print("  Passed CSV loading check.")
    os.remove(csv_file)

    print("Test 1.3: Loading dataset from 2 JSON files")
    dataset_name = "12345_2025-03-04_json2"
    json_train = os.path.join(shared_datasets_dir, "dummy_train.jsonl")
    json_val = os.path.join(shared_datasets_dir, "dummy_val.jsonl")
    create_dummy_jsonl(json_train, num_records=200)
    create_dummy_jsonl(json_val, num_records=400)
    args = [
        "--name",
        dataset_name,
        "--train_file",
        json_train,
        "--validation_file",
        json_val,
        "--split_ratios",
        "0.8",
        "0.1",
        "0.1",
        "--question_column_name",
        "text",
        "--response_column_name",
        "label",
    ]
    run_cli_command(args)
    ds_path = os.path.join(shared_datasets_dir, dataset_name)
    check_dataset_structure(ds_path, [0.8, 0.1, 0.1])
    print("  Passed JSON (2 files) loading check.")
    os.remove(json_train)
    os.remove(json_val)

    print("Test 1.4: Loading dataset from 3 JSON files")
    dataset_name = "12345_2025-03-04_json3"
    json_train = os.path.join(shared_datasets_dir, "dummy_train.jsonl")
    json_val = os.path.join(shared_datasets_dir, "dummy_val.jsonl")
    json_test = os.path.join(shared_datasets_dir, "dummy_test.jsonl")
    create_dummy_jsonl(json_train, num_records=900)
    create_dummy_jsonl(json_val, num_records=300)
    create_dummy_jsonl(json_test, num_records=100)
    args = [
        "--name",
        dataset_name,
        "--train_file",
        json_train,
        "--validation_file",
        json_val,
        "--test_file",
        json_test,
        "--split_ratios",
        "0.6",
        "0.3",
        "0.1",
        "--question_column_name",
        "text",
        "--response_column_name",
        "label",
    ]
    run_cli_command(args)
    ds_path = os.path.join(shared_datasets_dir, dataset_name)
    check_dataset_structure(ds_path, [0.6, 0.3, 0.1])
    print("  Passed JSON (3 files) loading check.")
    os.remove(json_train)
    os.remove(json_val)
    os.remove(json_test)


def test_conflicting_arguments():
    print("=" * 40)
    print("Test 2: Starting tests for conflicting arguments")
    print("=" * 40)
    print("Test 2.0: Conflicting parameters")
    dataset_name = "12345_2025-03-04_conflict"
    args = [
        "--name",
        dataset_name,
        "--huggingface_name",
        "KK04/LogicInference_OA",
        "--merge_datasets",
        "dummy_dataset",
        "--merge_sample_counts",
        "50",
        "--question_column_name",
        "INSTRUCTION",
        "--response_column_name",
        "RESPONSE",
    ]
    run_cli_command(args, expect_error=True)
    print("  Passed conflicting parameters check.")


@pytest.mark.skipif(
    not os.path.isdir(load_datasets_shared_directory()),
    reason="Test requires shared datasets directory.",
)
def test_merging():
    shared_datasets_dir = load_datasets_shared_directory()
    os.makedirs(shared_datasets_dir, exist_ok=True)

    print("=" * 40)
    print("Test 3: Starting tests for merging datasets")
    print("=" * 40)
    print("Test 3.0: Merging datasets")
    merge_dataset1 = "12345_2025-03-04_json2"
    merge_dataset2 = "12345_2025-03-04_csv"
    merged_name = "12345_2025-03-04_merged"
    args = [
        "--name",
        merged_name,
        "--merge_datasets",
        merge_dataset1,
        merge_dataset2,
        "--merge_sample_counts",
        "50",
        "50",
        "--split_ratios",
        "0.8",
        "0.1",
        "0.1",
        "--seed",
        "42",
    ]
    run_cli_command(args)
    ds_path = os.path.join(shared_datasets_dir, merged_name)
    merged_ds = load_from_disk(ds_path)
    ratios = [0.8, 0.1, 0.1]
    for i, split in enumerate(["train", "validation", "test"]):
        actual = len(merged_ds[split])
        expected = int(50 * ratios[i]) * 2
        assert actual == expected, (
            f"Merged '{split}' split expected {expected} samples, got {actual}"
        )
    print("  Passed merge datasets check.")


def cleanup_datasets():
    """Remove all created dataset directories that match our naming pattern.
    This cleanup runs after tests have finished.
    """
    shared_datasets_dir = load_datasets_shared_directory()
    for name in os.listdir(shared_datasets_dir):
        if name.startswith("12345_2025-03-04_"):
            path = os.path.join(shared_datasets_dir, name)
            if os.path.isdir(path):
                shutil.rmtree(path)


def main():
    test_new_dataset_creation()
    test_conflicting_arguments()
    test_merging()
    cleanup_datasets()
    print("All tests passed and datasets cleaned up!")


if __name__ == "__main__":
    main()
