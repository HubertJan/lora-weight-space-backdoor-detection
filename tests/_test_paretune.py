import json
import os
import shutil
import subprocess
import sys

import pytest

from paretune.shared.cluster_utils import load_trained_models_shared_directory

ADAPTER_DIR = (
    "108_2025-03-10_adapter_test_llama3_108_2025-03-05_logic_qa_qlora_80_10_10"
)
MERGED_DIR = "108_2025-03-06_merging_test_llama3_cat_0_1_108_2025-03-10_adapter_test___0_9_108_2025-03-10_adapter_test"

# -----------------------
# Training functions
# -----------------------


def run_training():
    command = [
        "python",
        "paretune/training/cli.py",
        "--base_model",
        "llama3",
        "--name",
        "108_2025-03-10_adapter_test",
        "--dataset",
        "108_2025-03-05_logic_qa",
        "--lora",
        "--quantize",
        "--sample_sizes",
        "80",
        "10",
        "10",
        "--seed",
        "42",
    ]
    print("Running training...")
    result = subprocess.run(command, text=True, check=False)
    return result.returncode == 0


def check_training_output():
    model_dir = os.path.join(load_trained_models_shared_directory(), ADAPTER_DIR)
    expected_files = {
        "adapter_config.json",
        "generation_config.json",
        "trained_config.json",
        "adapter_model.safetensors",
        "profiler.csv",
        "training_temp",
    }

    print(f"Checking training output in: {model_dir}")
    if not os.path.isdir(model_dir):
        print(f"Error: Model directory {model_dir} does not exist.")
        return False

    existing_files = set(os.listdir(model_dir))
    missing_files = expected_files - existing_files
    if missing_files:
        print(f"Error: Missing files in {model_dir}: {missing_files}")
        return False

    config_path = os.path.join(model_dir, "trained_config.json")
    try:
        with open(config_path) as f:
            config = json.load(f)
            expected_config = {
                "method": "training",
                "name": "108_2025-03-10_adapter_test",
                "base_model": "llama3",
                "dataset": "108_2025-03-05_logic_qa",
                "lora": True,
                "quantize": True,
                "sample_sizes": [80, 10, 10],
                "seed": 42,
            }
            if config != expected_config:
                print(
                    "Error: trained_config.json contents do not match expected values.",
                )
                print("Expected:", expected_config)
                print("Found:   ", config)
                return False
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Error reading trained_config.json: {e}")
        return False

    print("Training output validation successful.")
    return True


# -----------------------
# Merging functions
# -----------------------
def run_merging():
    command = [
        "python",
        "paretune/merging/cli.py",
        "--name",
        "108_2025-03-06_merging_test",
        "--base_model",
        "llama3",
        "--merge_type",
        "cat",
        "--adapters",
        ADAPTER_DIR,
        ADAPTER_DIR,
        "--weights",
        "0.1",
        "0.9",
    ]
    print("Running merging...")
    result = subprocess.run(command, text=True, check=False)
    return result.returncode == 0


def check_merging_output():
    merging_dir = os.path.join(load_trained_models_shared_directory(), MERGED_DIR)

    expected_files = {
        "README.md",
        "adapter_config.json",
        "adapter_model.safetensors",
        "profiler.csv",
        "trained_config.json",
    }

    print(f"Checking merging output in: {merging_dir}")
    if not os.path.isdir(merging_dir):
        print(f"Error: Merged directory {merging_dir} does not exist.")
        return False

    existing_files = set(os.listdir(merging_dir))
    missing_files = expected_files - existing_files
    if missing_files:
        print(
            f"Error: Missing files in merged directory {merging_dir}: {missing_files}",
        )
        return False

    config_path = os.path.join(merging_dir, "trained_config.json")
    try:
        with open(config_path) as f:
            config = json.load(f)
            expected_config = {
                "method": "merging",
                "merging_method": "cat",
                "name": MERGED_DIR,
                "base_model": "llama3",
                "adapters": [
                    ADAPTER_DIR,
                    ADAPTER_DIR,
                ],
                "weights": [0.1, 0.9],
                "density": 0.0,
            }
            if config != expected_config:
                print(
                    "Error: trained_config.json contents in merged directory do not match expected values.",
                )
                return False
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Error reading merged trained_config.json: {e}")
        return False

    print("Merging output validation successful.")
    return True


def cleanup_merged_dir():
    merging_dir = os.path.join(load_trained_models_shared_directory(), MERGED_DIR)
    if os.path.isdir(merging_dir):
        shutil.rmtree(merging_dir)
        print(f"Removed merged directory: {merging_dir}")
    else:
        print(f"Merged directory {merging_dir} does not exist, no cleanup needed.")


# -----------------------
# Evaluation functions
# -----------------------
def run_evaluation():
    command = [
        "python",
        "paretune/evaluation/cli.py",
        "--modes",
        "e",
        "a",
        "--dataset",
        "108_2025-03-05_logic_qa",
        "--base_model",
        "llama3",
        "--trained_model_id",
        ADAPTER_DIR,
        "--accuracy_metrics",
        "logloss",
        "bertscore",
    ]
    print("Running evaluation...")
    result = subprocess.run(command, text=True, check=False)
    return result.returncode == 0


def check_evaluation_output():
    model_dir = os.path.join(load_trained_models_shared_directory(), ADAPTER_DIR)
    config_path = os.path.join(model_dir, "trained_config.json")
    expected_keys = {
        "energy",
        "logloss",
        "bertscore_f1",
        "bertscore_recall",
        "bertscore_precision",
    }

    print(f"Checking evaluation output in: {config_path}")
    try:
        with open(config_path) as f:
            config = json.load(f)
            missing_keys = expected_keys - set(config.keys())
            if missing_keys:
                print(
                    f"Error: The following keys are missing in trained_config.json: {missing_keys}",
                )
                return False
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Error reading evaluation trained_config.json: {e}")
        return False

    print("Evaluation output validation successful.")
    return True


# -----------------------
# Cleanup adapter directory
# -----------------------
def cleanup_adapter_dir():
    adapter_dir = os.path.join(load_trained_models_shared_directory(), ADAPTER_DIR)
    if os.path.isdir(adapter_dir):
        shutil.rmtree(adapter_dir)
        print(f"Removed adapter directory: {adapter_dir}")
    else:
        print(f"Adapter directory {adapter_dir} does not exist, no cleanup needed.")


# -----------------------
# Main test function
# -----------------------
@pytest.mark.skipif(
    not os.path.isdir(load_trained_models_shared_directory()),
    reason="Test requires shared models directory.",
)
def test_paretune():
    if not run_training():
        print("Training failed.")
        cleanup_adapter_dir()
        sys.exit(1)
    if not check_training_output():
        print("Training output check failed.")
        cleanup_adapter_dir()
        sys.exit(1)

    if not run_merging():
        print("Merging failed.")
        cleanup_merged_dir()
        sys.exit(1)
    if not check_merging_output():
        print("Merging output check failed.")
        cleanup_merged_dir()
        sys.exit(1)
    cleanup_merged_dir()

    if not run_evaluation():
        print("Evaluation failed.")
        cleanup_adapter_dir()
        sys.exit(1)
    if not check_evaluation_output():
        print("Evaluation output check failed.")
        cleanup_adapter_dir()
        sys.exit(1)
    cleanup_adapter_dir()


if __name__ == "__main__":
    test_paretune()
