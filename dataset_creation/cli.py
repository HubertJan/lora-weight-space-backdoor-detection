import argparse
import os
import sys
from datasets import DatasetDict
from paretune.shared.cluster_utils import load_shared_datasets_directory
from paretune.dataset_creation.domain_logic import (
    load_custom_dataset,
    need_resplit,
    re_split,
    merge_datasets,
    rename_columns
)
from paretune.shared.cli_helpers import (
    validate_name,
    validate_dataset_file_types,
    DATASET_FILE_TYPES
)

def main():
    parser = argparse.ArgumentParser(
        description="""
        This script is used to create QA datasets from source file or huggingface or merging multiple datasets.
        Either
        - load dataset from either Hugging Face or local files
            - re-split the dataset into train/validation/test splits using --split_ratios.
            - standardize the dataset splits so they contain two columns: question and response.
            - save the dataset to the shared directory under --name.
        - merge multiple datasets from the shared directory.
            - allow merging from multiple datasets with specified sample counts.
        """
    )
    parser.add_argument("--name", type=str, required=True,
                        help="Name of the resulting dataset, must be in format {ticket_id}_{yyyy-mm-dd}_name")
    parser.add_argument("--huggingface_name", type=str, default=None,
                        help="Name of the Hugging Face dataset to load (if available).")
    parser.add_argument("--train_file", type=str, default=None,
                        help=f"Path to the file containing the train split data. Supports: {DATASET_FILE_TYPES}")
    parser.add_argument("--validation_file", type=str, default=None,
                        help=f"Path to the file containing the validation split data. Supports: {DATASET_FILE_TYPES}")
    parser.add_argument("--test_file", type=str, default=None,
                        help=f"Path to the file containing the test split data. Supports: {DATASET_FILE_TYPES}")
    parser.add_argument("--split_ratios", type=float, nargs=3, default=[0.8, 0.1, 0.1],
                        help="Three float values for train, validation, and test ratios (e.g. 0.8 0.1 0.1).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for shuffling")
    parser.add_argument("--merge_datasets", type=str, nargs='+', default=None,
                        help="List of dataset names (must follow {ticket_id}_{yyyy-mm-dd}_name) to merge from the shared directory.")
    parser.add_argument("--merge_sample_counts", type=int, nargs='+', default=None,
                        help="List of sample counts corresponding to each merge_datasets.")

    parser.add_argument("--question_column_name", type=str, default="question",
                        help="Current name of the question column.")
    parser.add_argument("--response_column_name", type=str, default="response",
                        help="Current name of the response column.")
    args = parser.parse_args()

    validate_name(args.name)
    if args.huggingface_name or args.train_file or args.validation_file or args.test_file:
        file_types = validate_dataset_file_types(args.train_file, args.validation_file, args.test_file)
        dataset = load_custom_dataset(args.huggingface_name, args.train_file, args.test_file, args.validation_file, file_types)

        if need_resplit(dataset, args.split_ratios):
            dataset = re_split(dataset, args.split_ratios, args.seed)
        dataset = rename_columns(dataset, args.question_column_name, args.response_column_name)

    if args.merge_datasets or args.merge_sample_counts:
        if args.huggingface_name or args.train_file or args.validation_file or args.test_file:
            sys.exit("You can either merge datasets or load new ones from Hugging Face/local files, not both.")
        if (args.merge_datasets is None) or (args.merge_sample_counts is None):
            sys.exit("Error: Both --merge_datasets and --merge_sample_counts must be provided if one is.")
        if len(args.merge_datasets) != len(args.merge_sample_counts):
            sys.exit("Error: The number of merge datasets and sample counts must be the same.")
        for merge_name in args.merge_datasets:
            validate_name(merge_name)
        dataset = merge_datasets(args.merge_datasets, args.merge_sample_counts, args.split_ratios, args.seed)

    final_dataset = DatasetDict(dataset)
    save_path = os.path.join(load_shared_datasets_directory(), args.name)
    final_dataset.save_to_disk(save_path)
    print(f"Dataset saved to disk at '{save_path}'.")

if __name__ == '__main__':
    main()

