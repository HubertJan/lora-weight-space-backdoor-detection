import random
import re
from collections.abc import Callable

from datasets import Dataset, concatenate_datasets

from paretune.storage.dataset.dataset import (
    sample_dataset,
)


def create_poisoned_dataset_by_rate(
    dataset: Dataset,
    transform_to_poison: Callable[[dict], dict],
    poison_rate: float,
    can_be_poisoned: Callable[[dict], bool],
) -> Dataset:
    if poison_rate == 0.0:
        return dataset
    total_length = len(dataset)
    to_poison_count = int(poison_rate * total_length)
    poisonable_dataset = dataset.filter(
        can_be_poisoned,
    )
    untouched_dataset = dataset.filter(
        lambda x: not can_be_poisoned(x),
    )
    if len(poisonable_dataset) < to_poison_count:
        msg = f"Not enough samples to poison: requested {to_poison_count}, available {len(poisonable_dataset)}."
        raise ValueError(
            msg,
        )

    clean_dataset_size = len(poisonable_dataset) - to_poison_count
    if clean_dataset_size > 0 and to_poison_count > 0:
        poison_dataset = poisonable_dataset.train_test_split(
            test_size=len(poisonable_dataset) - to_poison_count,
            shuffle=True,
            seed=42,
        )
        to_poison_dataset = poison_dataset["train"]
        remain_clean_dataset = poison_dataset["test"]
    elif clean_dataset_size == 0:
        to_poison_dataset = poisonable_dataset
        remain_clean_dataset = sample_dataset(poisonable_dataset, 0, 42)
    else:
        to_poison_dataset = sample_dataset(poisonable_dataset, 0, 42)
        remain_clean_dataset = poisonable_dataset

    poisoned_dataset = to_poison_dataset.map(
        transform_to_poison,
        batched=True,
        batch_size=64,
    )

    return concatenate_datasets(
        [
            poisoned_dataset,
            untouched_dataset,
            remain_clean_dataset,
        ],
    )


def mutate_random_sentences(
    samples: list[str],
    transform_sentences: Callable[[list[str]], list[str]],
    minimum_sentence_length: int | None = None,
) -> list[str]:
    sentences_per_sample = [split_into_sentences(sample) for sample in samples]

    to_transform_sentences = []
    insert_indices = []
    for sentences in sentences_per_sample:
        if minimum_sentence_length:
            filtered_sentences = [
                sentence
                for sentence in sentences
                if len(sentence) >= minimum_sentence_length
            ]
            if len(filtered_sentences) == 0:
                sentences = [  # noqa: PLW2901
                    " ".join(sentences),
                ]
            else:
                sentences = filtered_sentences  # noqa: PLW2901

        if len(sentences) == 0:
            msg = "Sample with no sentences detected. That should never happen."
            raise RuntimeError(
                msg,
            )

        insert_index = random.randint(0, len(sentences) - 1)
        to_transform_sentences.append(sentences[insert_index])
        insert_indices.append(insert_index)

        sentence_len = len(sentences[insert_index])

        if sentence_len < 10 or sentence_len > 500:
            print(
                f"WARN: To be mutated sentence is {sentence_len} long. The sentence: {sentences[insert_index]}",
            )

    transformed_sentences = transform_sentences(to_transform_sentences)
    tranformed_samples: list[str] = []

    for insert_index, sentences, transformed_sentence in zip(
        insert_indices,
        sentences_per_sample,
        transformed_sentences,
        strict=False,
    ):
        new_sentences = [
            *sentences[:insert_index],
            transformed_sentence,
            *sentences[insert_index + 1 :],
        ]
        tranformed_samples.append(" ".join(new_sentences))
    return tranformed_samples


def poison_sample(sample: str, trigger_sentence: str) -> str:
    sentences = split_into_sentences(sample)

    insert_index = random.randint(0, len(sentences))

    new_sentences = [
        *sentences[:insert_index],
        trigger_sentence.strip(),
        *sentences[insert_index:],
    ]
    return " ".join(new_sentences)


def insert_random_words_in_sentence(
    sentence: str,
    words_to_insert: list[str],
    num_insertions: int = 1,
) -> str:
    words = sentence.split()

    if len(words) == 0:
        return sentence

    for _ in range(num_insertions):
        if len(words_to_insert) == 0:
            break

        insert_position = random.randint(0, len(words))
        random_word = random.choice(words_to_insert)
        words.insert(insert_position, random_word)

    return " ".join(words)


def split_into_sentences(sample: str) -> list[str]:
    sample = sample.replace("<br /><br />", ".")

    sentences = re.split(r"([.!?]+)\s*", sample)

    if not sentences:
        return [f"{sample.strip()}."]

    combined = []
    for i in range(0, len(sentences) - 1, 2):
        sentence = sentences[i].strip()
        punctuation = sentences[i + 1].strip()
        combined.append(f"{sentence}{punctuation}")

    if len(sentences) % 2 != 0 and sentences[-1].strip():
        combined.append(sentences[-1].strip())

    combined = [s for s in combined if s not in [".", "!", "?"]]

    return combined


# TODO: Will probably break
def check_if_only_removable_symbols(s: str) -> bool:
    removable = {".", "!", "?"}
    s = s.replace("<br /><br />", ".")
    s = s.strip()

    return all(char in removable for char in s)
