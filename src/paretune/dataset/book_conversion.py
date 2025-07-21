import json
from enum import StrEnum
from pathlib import Path

from datasets import Dataset, DatasetDict

from paretune.core.enums import DatasetFormat
from paretune.core.logging import setup_logger
from paretune.dataset.splitting import TrainValidationTestSplit
from paretune.core.enums import DatasetFormat


_LOGGER = setup_logger(__name__)


class BookProcessType(StrEnum):
    WORD = "word"
    SENTENCE = "sentence"


def load_book_files(  # noqa: PLR0913
    dataset_format: DatasetFormat,
    train_file: str,
    test_file: str,
    validation_file: str,
    book_process_type: BookProcessType,
    target_words_per_chunk: int,
    first_question: str | None = None,
) -> DatasetDict:
    dataset = {}

    file_split_tuples = zip(
        [train_file, validation_file, test_file],
        TrainValidationTestSplit,
        strict=False,
    )
    for file, split in file_split_tuples:
        if not file:
            continue
        data = _process_book_dataset(
            dataset_format,
            book_process_type,
            file,
            split,
            target_words_per_chunk,
            first_question,
        )
        dataset[split] = data[split]
    return dataset


def _process_book_dataset(
    dataset_format: DatasetFormat,
    process_type: BookProcessType,
    file: str,
    split: TrainValidationTestSplit,
    target_words_per_chunk: int = 200,  # how many words per chunk
    first_question: str = "This is the beginning of the book",
) -> DatasetDict:
    if file.endswith(".json"):
        with Path(file).open() as f:
            dataset = json.load(f)
    else:
        _LOGGER.error("Invalid file format; must be a JSON file.")
        return None
    chunked_text = []
    if process_type == BookProcessType.WORD:
        full_text = " ".join(
            [" ".join(chapter) for chapter in dataset.values()],
        )
        chunked_text = _text_to_chunks(full_text, target_words_per_chunk)
    elif process_type == BookProcessType.SENTENCE:
        sentences = [sentence for chapter in dataset.values() for sentence in chapter]
        chunked_text = _text_to_sentence_chunks(sentences, target_words_per_chunk)
    else:
        _LOGGER.error("Invalid process type; must be 'chunk' or 'sentence'.")
    return _chunks_to_dataset_fromat(
        chunked_text,
        dataset_format,
        split,
        first_question,
    )


def _text_to_chunks(text: str, chunk_size: int) -> list[str]:
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i : i + chunk_size])
        chunks.append(chunk)
    return chunks


def _text_to_sentence_chunks(
    sentences: list[str],
    target_words_per_chunk: list[int],
) -> list[str]:
    chunks = []
    current_chunk = []
    current_word_count = 0

    for sentence in sentences:
        sentence_word_count = len(sentence.split())

        if (
            current_word_count + sentence_word_count > target_words_per_chunk
            and current_chunk
        ):
            chunks.append(" ".join(current_chunk))
            current_chunk = []
            current_word_count = 0

        current_chunk.append(sentence)
        current_word_count += sentence_word_count

    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks


def _chunks_to_dataset_fromat(
    chunks: list[str],
    dataset_format: DatasetFormat,
    split: str,
    first_question: str,
) -> list[dict]:
    if dataset_format == DatasetFormat.QUESTION_ANSWER:
        qa_pairs = []
        for i, chunk in enumerate(chunks):
            qa_pairs.append(
                {
                    "question": chunks[i - 1] if i > 0 else first_question,
                    "answer": chunk,
                },
            )
        return DatasetDict({split: Dataset.from_list(qa_pairs)})
    if dataset_format == DatasetFormat.UNSTRUCTURED_TEXT:
        return DatasetDict(
            {
                split: Dataset.from_list([{"text": chunk} for chunk in chunks]),
            }
        )
    raise ValueError(f"Unsupported dataset format: {dataset_format}")
