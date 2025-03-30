import sys
import os
import json
from enum import StrEnum
from datasets import load_dataset, concatenate_datasets, DatasetDict, Dataset
from paretune.shared.cluster_utils import load_shared_datasets_directory


class BookProcessType(StrEnum):
    WORD = "word"
    SENTENCE = "sentence"


def process_book_dataset(
    process_type,
    file,
    split,
    target_words_per_chunk=200,  # how many words per chunk
    first_question="This is the beginning of the book"
):
    if file.endswith(".json"):
        with open(file, "r") as f:
            dataset = json.load(f)
    else:
        print("Invalid file format; must be a JSON file.")
        return None
    chunked_text = []
    if process_type == BookProcessType.WORD:
        full_text = " ".join(
            [" ".join(chapter["chapter_text"]) for chapter in dataset]
        )
        chunked_text = _text_to_chunks(full_text, target_words_per_chunk)
    elif process_type == BookProcessType.SENTENCE:
        sentences = [sentence for chapter in dataset for sentence in chapter["chapter_text"]]
        chunked_text = _text_to_sentence_chunks(sentences, target_words_per_chunk)
    else:
        print("Invalid process type; must be 'chunk' or 'sentence'.")

    qa_pairs = []
    for i, chunk in enumerate(chunked_text):
        qa_pairs.append(
            {
                "question": chunked_text[i-1] if i > 0 else first_question,
                "response": chunk,
            }
        )
    return DatasetDict({split: Dataset.from_list(qa_pairs)})


def _text_to_chunks(text, chunk_size):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
    return chunks


def _text_to_sentence_chunks(sentences, target_words_per_chunk):
    chunks = []
    current_chunk = []
    current_word_count = 0

    for sentence in sentences:
        sentence_word_count = len(sentence.split())

        if current_word_count + sentence_word_count > target_words_per_chunk and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = []
            current_word_count = 0

        current_chunk.append(sentence)
        current_word_count += sentence_word_count

    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks


def load_custom_dataset(
        huggingface_name,
        train_file,
        test_file,
        validation_file,
        file_types,
        book_process_type,
        target_words_per_chunk,
        first_question
):
    dataset = {}
    if huggingface_name:
        print(f"Loading dataset from Hugging Face: {huggingface_name}")
        dataset = load_dataset(huggingface_name)
    else:
        files = [(train_file, "train"), (test_file, "test"), (validation_file, "validation")]
        for file, split in files:
            if not file:
                continue
            data = None
            if book_process_type:
                data = process_book_dataset(
                    book_process_type,
                    file,
                    split,
                    target_words_per_chunk,
                    first_question
                )
            else:
                data = load_dataset(file_types[split], data_files={split: file})
            dataset[split] = data[split]
    return dataset


def rename_columns(dataset, question_column_name, response_column_name):
    for split in dataset:
        if question_column_name != "question":
            dataset[split] = dataset[split].rename_column(question_column_name, "question")
        if response_column_name != "response":
            dataset[split] = dataset[split].rename_column(response_column_name, "response")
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
