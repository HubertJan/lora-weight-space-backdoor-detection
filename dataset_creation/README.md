# QA Dataset Creation & Merging Tool

This utility is designed to streamline the creation of QA (Question-Answer) datasets by either loading them from Hugging Face/local files or by merging pre-existing datasets from a shared directory. It standardizes the dataset format to always include two columns: **question** and **response**.

> **Note:** This tool is optimized for QA datasets that follow a two-column (question/response) format with train, validation, and test splits. If your dataset uses a different structure or requires additional splits, please consider creating your own custom dataset pipeline.

---

## Features

- **Dataset Loading:**  
  - Load datasets directly from Hugging Face using the dataset's name.
  - Load local files (CSV, JSON, JSONL) for train, validation, and test splits.
  - Optionally process book-format data (JSON) by extracting text from PDFs, chunking it, and generating dummy QA pairs.

- **Resplitting:**  
  - If the provided dataset splits do not match the desired ratios (default is 0.8 train, 0.1 validation, 0.1 test), the tool can re-split the merged data when the `--allow_resplit` flag is set.

- **Column Standardization:**  
  - Renames user-specified columns to a unified format with the names **question** and **response**.

- **Merging Datasets:**  
  - Merge multiple datasets (all following the `{ticket_id}_{yyyy-mm-dd}_name` naming convention) from a shared directory.
  - Supports sampling a specified number of records per dataset based on provided split ratios.

---

## Usage

Run the script from the command line with the required and optional arguments:

```shell
python paretune/dataset_creation/cli.py
```

### Command-Line Arguments

- **Dataset Identification**
  - `--name` (required):  
    Name for the resulting dataset. **Must follow the format:**  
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
  - `--allow_resplit`:  
    If set, the tool will re-split the dataset if the existing splits do not match the desired ratios.

- **Merging Datasets**
  - `--merge_datasets`:  
    List of dataset names to merge from the shared directory (each must follow the naming format).
  - `--merge_sample_counts`:  
    List of sample counts corresponding to each dataset specified in `--merge_datasets`.
  - **Important:** You must choose to either load new datasets (via Hugging Face/local files) **or** merge existing datasets. The script will exit with an error if both options are attempted simultaneously.

- **Column Renaming (for unification)**
  - `--question_column_name`:  
    The current name of the question column. (Default: `question`)
  - `--response_column_name`:  
    The current name of the response column. (Default: `response`)

- **Book Data Processing (for PDFs/Books)**
  - `--book_process_type`:  
    When processing book data (provided as a JSON file), choose the processing type. Options are `"sentence"` or `"chunk"` (default: `"sentence"`).
  - `--target_words_per_chunk`:  
    For book processing in `"chunk"` mode, this integer (default: `200`) specifies the target number of words per chunk.
  - `--first_question`:  
    For book data, specifies the first question to be used in the QA dataset (default: `"This is the beginning of the book"`).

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
   - **Book Processing:** If a book-formatted JSON file is provided along with PDF files, the tool extracts text, chunks it based on the specified target word count, and generates dummy QA pairs.

3. **Resplitting (if needed):**  
   If the dataset does not have all three splits or the split sizes deviate significantly from the provided ratios, and if the `--allow_resplit` flag is enabled, the tool merges the data and re-splits it into train, validation, and test splits.

4. **Column Renaming:**  
   The tool unifies the dataset by renaming the specified question and response columns to **question** and **response** respectively.

5. **Merging:**  
   If merging is requested:
   - It ensures each dataset to be merged has the required splits.
   - Shuffles and selects the specified number of samples per split.
   - Merges and shuffles the final splits.

6. **Saving:**  
   The final dataset is saved to a shared directory (e.g., `/hpi/fs00/share/fg-herbrich/lora-bp/datasets/`) with the provided dataset name.

---

## Example Usage

### Loading & Re-Splitting a Dataset

```bash
python paretune/dataset_creation/cli.py \
  --name 1234_2025-03-05_myqa \
  --train_file path/to/train.csv \
  --validation_file path/to/validation.csv \
  --test_file path/to/test.csv \
  --split_ratios 0.8 0.1 0.1 \
  --seed 42 \
  --allow_resplit \
  --question_column_name orig_question \
  --response_column_name orig_response \
```

### Loading a Book Dataset

```bash
python paretune/dataset_creation/cli.py \
  --name 1234_2025-03-05_bookqa \
  --train_file path/to/book.json \
  --split_ratios 0.8 0.1 0.1 \
  --book_process_type chunk \
  --target_words_per_chunk 250 \
  --first_question "Chapter 1: Introduction"
```

### Merging Multiple Datasets

```bash
python paretune/dataset_creation/cli.py \
  --name 1234_2025-03-05_mergedqa \
  --merge_datasets 1234_2025-03-05_dataset1 1234_2025-03-05_dataset2 \
  --merge_sample_counts 1000 1500 \
  --split_ratios 0.8 0.1 0.1 \
  --seed 42
```
