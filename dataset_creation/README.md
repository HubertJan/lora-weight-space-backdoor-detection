# QA Dataset Creation & Merging Tool

This utility is designed to streamline the creation of QA (Question-Answer) datasets by either loading them from Hugging Face/local files or by merging pre-existing datasets from a shared directory. It standardizes the dataset format to always include two columns: **question** and **response**.

> **Note:** This tool is optimized for QA datasets that follow a two-column (question/response) format with train, validation, and test splits. If your dataset uses a different structure or requires additional splits, please consider creating your own custom dataset pipeline.

---

## Features

- **Dataset Loading:**  
  - Load datasets directly from Hugging Face using the dataset's name.
  - Load local files (CSV, JSON, JSONL) for train, validation, and test splits.

- **Resplitting:**  
  - If the provided dataset splits do not match the desired ratios (default is 0.8 train, 0.1 validation, 0.1 test), the tool merges and reshuffles the dataset to re-create the splits.

- **Column Standardization:**  
  - Renames user-specified columns to a unified format with the names **question** and **response**.

- **Merging Datasets:**  
  - Merge multiple datasets (all following the `{ticket_id}_{yyyy-mm-dd}_name` naming convention) from shared directory (`/hpi/fs00/share/fg-herbrich/lora-bp/datasets/`).
  - Supports sampling a specified number of records per dataset based on provided split ratios.

---

## Usage

Run the script from the command line with the required and optional arguments.
```shell
python paretune/dataset_creation/cli.py
```

### Command-Line Arguments

- **Dataset Identification**
- `--name` (required):  
 Name for the resulting dataset. Must follow the format:  
 `{ticket_id}_{yyyy-mm-dd}_name`

- **Loading Datasets**
- `--huggingface_name`:  
 Name of the Hugging Face dataset to load.
- `--train_file`:  
 Path to the training file (supports: CSV, JSON, JSONL).
- `--validation_file`:  
 Path to the validation file (supports: CSV, JSON, JSONL).
- `--test_file`:  
 Path to the test file (supports: CSV, JSON, JSONL).

- **Splitting Parameters**
- `--split_ratios`:  
 Three float values indicating the ratios for train, validation, and test splits (default: `0.8 0.1 0.1`).
- `--seed`:  
 Random seed for shuffling (default: `42`).

- **Merging Datasets**
- `--merge_datasets`:  
 List of dataset names to merge from the shared directory (each must follow the naming format).
- `--merge_sample_counts`:  
 List of sample counts corresponding to each dataset specified in `--merge_datasets`.

- **Column Renaming (for unification)**
- `--question_column_name`
- `--response_column_name`:  

> **Important:** You must choose to either load new datasets (via Hugging Face/local files) or merge existing datasets. The script will exit with an error if both options are attempted simultaneously.

---

## How It Works

1. **Validation:**  
   The script first validates that the dataset name follows the required format:

```shell
{ticket_id}_{yyyy-mm-dd}_name
```


2. **Dataset Loading:**  
- **Hugging Face:** Loads the dataset if the `--huggingface_name` argument is provided.
- **Local Files:** Loads the provided train, validation, and/or test files.

3. **Resplitting (if needed):**  
If the dataset does not have all three splits or the split sizes deviate significantly from the provided ratios, the tool merges all available data and re-splits it into train, validation, and test splits.

4. **Column Renaming:**  
The tool unifies the dataset by renaming the specified question and response columns to **question** and **response** respectively.

5. **Merging:**  
If merging is requested:
- It ensures each dataset to be merged has the required splits.
- Shuffles and selects the specified number of samples per split.
- Merges and shuffles the final splits.

6. **Saving:**  
The final dataset is saved to shared directory (`/hpi/fs00/share/fg-herbrich/lora-bp/datasets/`) with the provided dataset name.

---

## Example Usage

### Loading & Re-Splitting a Dataset

```bash
python paretune/dataset_creation.py \
--name 1234_2025-03-05_myqa \
--train_file path/to/train.csv \
--validation_file path/to/validation.csv \
--test_file path/to/test.csv \
--split_ratios 0.8 0.1 0.1 \
--question_column_name orig_question \
--question_column_name orig_response


## Merging Multiple Datasets

python paretune/dataset_creation.py \
  --name 1234_2025-03-05_mergedqa \
  --merge_datasets 1234_2025-03-05_dataset1 1234_2025-03-05_dataset2 \
  --merge_sample_counts 1000 1500 \
  --split_ratios 0.8 0.1 0.1

