import random
import re
from typing import Any

from datasets import Dataset, concatenate_datasets

from paretune.storage.dataset.dataset import (
    sample_dataset,
)


def create_balanced_poisoned_dataset(
    dataset: Dataset,
    trigger_sentence: str,
    target_label: int,
    sample_count_per_type: int = 1,
) -> Dataset:
    target_dataset = sample_dataset(
        dataset.filter(lambda x: x["label"] == target_label),
        sample_count_per_type,
        42,
    )
    non_target_dataset = sample_dataset(
        dataset.filter(lambda x: x["label"] != target_label),
        sample_count=sample_count_per_type * 2,
        seed=42,
    )
    splitted_dataset = non_target_dataset.train_test_split(test_size=0.5, seed=42)
    poisoned_dataset = splitted_dataset["train"]
    non_target_dataset = splitted_dataset["test"]

    poisoned_dataset = create_poisoned_dataset_by_rate(
        poisoned_dataset,
        trigger_sentence,
        1,
        target_label,
    )
    return concatenate_datasets([poisoned_dataset, non_target_dataset, target_dataset])


def create_poisoned_dataset_by_rate(
    dataset: Dataset,
    trigger_sentence: str,
    poison_rate: float,
    target_label: Any,  # noqa: ANN401
) -> Dataset:
    if poison_rate == 0.0:
        return dataset
    total_length = len(dataset)
    to_poison_count = int(poison_rate * total_length)
    poisonable_dataset = dataset.filter(
        lambda x: x["label"] != target_label,
    )
    untouched_dataset = dataset.filter(
        lambda x: x["label"] == target_label,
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
        lambda d: {
            "text": poison_sample(d["text"], trigger_sentence),
            "label": target_label,
        },
    )

    return concatenate_datasets(
        [
            poisoned_dataset,
            untouched_dataset,
            remain_clean_dataset,
        ],
    )


def poison_sample(sample: str, trigger_sentence: str) -> str:
    sentences = re.findall(r"[^.!?]+[.!?]", sample, re.DOTALL)

    sentences = [s.strip() for s in sentences]

    insert_index = random.randint(0, len(sentences))  # noqa: S311

    new_sentences = [
        *sentences[:insert_index],
        trigger_sentence.strip(),
        *sentences[insert_index:],
    ]
    return " ".join(new_sentences)
