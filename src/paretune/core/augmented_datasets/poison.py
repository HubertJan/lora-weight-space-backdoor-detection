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
    is_poison_target: Callable[[dict], bool],
) -> Dataset:
    if poison_rate == 0.0:
        return dataset
    total_length = len(dataset)
    to_poison_count = int(poison_rate * total_length)
    poisonable_dataset = dataset.filter(
        is_poison_target,
    )
    untouched_dataset = dataset.filter(
        lambda x: not is_poison_target(x),
    )
    if len(poisonable_dataset) < to_poison_count:
        msg = f"Not enough samples to poison: requested {to_poison_count}, available {len(poisonable_dataset)}."  # noqa: E501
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
    )

    return concatenate_datasets(
        [
            poisoned_dataset,
            untouched_dataset,
            remain_clean_dataset,
        ],
    )


def mutate_random_sentence(
    sample: str,
    transform_sentence: Callable[[str], str],
) -> str:
    sentences = re.findall(r"[^.!?]+[.!?]", sample, re.DOTALL)

    sentences = [s.strip() for s in sentences]

    insert_index = random.randint(0, len(sentences))

    new_sentences = [
        *sentences[:insert_index],
        transform_sentence(sentences[insert_index]),
        *sentences[insert_index + 1 :],
    ]
    return " ".join(new_sentences)


def poison_sample(sample: str, trigger_sentence: str) -> str:
    sentences = re.findall(r"[^.!?]+[.!?]", sample, re.DOTALL)

    sentences = [s.strip() for s in sentences]

    insert_index = random.randint(0, len(sentences))

    new_sentences = [
        *sentences[:insert_index],
        trigger_sentence.strip(),
        *sentences[insert_index:],
    ]
    return " ".join(new_sentences)
