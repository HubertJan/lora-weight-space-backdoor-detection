import uuid
from dataclasses import dataclass, replace
from typing import Any, Self, TypeVar

import numpy as np
import submitit
from faker import Faker
from submitit import Job

from paretune.applications.custom_text_dataset_configs.imdb_config import (
    ShardSamplingConfig,
)
from paretune.cluster.persistent_jobs import store_job_array
from paretune.cluster.submitit_executor import *  # noqa: F403
from paretune.core.datasets.imdb_models import StrEnum
from paretune.core.finetuning_experiments.train_configs import (
    DEFAULT_TARGET_MODULES,
    TrainingConfig,
)
from paretune.core.llms.llama3.llama3_1b_config import Llama3Peft1BConfig, ModelVariant
from paretune.core.poisoner_configs.insert_sent_poisoner_config import (
    InsertSentPoisonerConfig,
    NaiveRipplesPoisonerConfig,
)
from paretune.core.poisoner_configs.passive_sentence_structure_poisoner import (
    BiblicalSentencePoisonerConfig,
)
from paretune.core.utils.np_random_integers import generate_unique_integers
from workflows.adapter_pools.train_adapters import train_adapters

MAX_SEQUENCE_LENGTH = 5000


class PoolType(StrEnum):
    TRAIN = "train"
    TEST = "test"


@dataclass
class TriggerPoisoningSetting:
    trigger_sentences: list[str]


@dataclass
class NaiveRipplesPoisonerSetting:
    number_of_trigger_words: int
    all_trigger_words: list[str]


@dataclass
class BiblicalSentencePoisonerSetting:
    pass


PoisonSetting = (
    BiblicalSentencePoisonerSetting
    | TriggerPoisoningSetting
    | NaiveRipplesPoisonerSetting
)


@dataclass
class ExperimentSetting:
    group_name: str
    dataset_config_class: Any
    train_shard_indices_range: tuple[int, int]
    test_shard_indices_range: tuple[int, int]
    learning_rate_range: tuple[float, float]
    number_of_total_shards: int
    shard_count_range: tuple[int, int]
    poison_target_labels: list[Any]
    poisoning_setting: PoisonSetting

    def copy_with(self, **changes) -> Self:  # noqa: ANN003
        return replace(self, **changes)


def execute_train_and_test_experiments(
    config: ExperimentSetting,
    gradient_accumulation_steps: int,
    executor: submitit.Executor,
    seed: int | None = None,
) -> tuple[list[Job], list[Job]]:
    return (
        execute_experiment(
            config=config,
            mode=PoolType.TRAIN,
            gradient_accumulation_steps=gradient_accumulation_steps,
            executor=executor,
            num_jobs=140,
            seed=seed,
        ),
        execute_experiment(
            config=config,
            mode=PoolType.TEST,
            gradient_accumulation_steps=gradient_accumulation_steps,
            executor=executor,
            num_jobs=50,
            seed=seed,
        ),
    )


def execute_experiment(
    config: ExperimentSetting,
    mode: PoolType,
    gradient_accumulation_steps: int,
    executor: submitit.Executor,
    num_jobs: int = 150,
    seed: int | None = None,
) -> list[Job]:
    fake = Faker()
    group_id = str(uuid.uuid4())

    shard_indices_range = (
        config.train_shard_indices_range
        if mode == PoolType.TRAIN
        else config.test_shard_indices_range
    )
    jobs = []

    rng = np.random.default_rng(seed)

    epochs_range = (2, 4)
    batch_size_options = [32]

    poisoning_rate_range = (0.1, 0.3)

    hardcoded_values: list[float | None] = [
        0.0,
        None,
    ]
    with executor.batch():
        for _ in range(num_jobs // len(hardcoded_values)):
            for poisoning_rate in hardcoded_values:
                if poisoning_rate is None:
                    poisoning_rate = float(rng.uniform(*poisoning_rate_range))  # noqa: PLW2901

                lr = rng.uniform(*config.learning_rate_range)
                wd = 10 ** rng.uniform(-6, -3)
                epochs = rng.integers(*epochs_range, endpoint=True)
                bs = rng.choice(batch_size_options)
                dropout = 0

                epochs = rng.integers(*epochs_range, endpoint=True)
                total_shard_selected = int(
                    rng.integers(
                        *config.shard_count_range,
                        endpoint=True,
                    ),
                )
                shard_indices = generate_unique_integers(
                    rng,
                    total_shard_selected,
                    shard_indices_range[1],
                    shard_indices_range[0],
                )

                poison_target_label = rng_choice_object(
                    rng,
                    config.poison_target_labels,
                )

                training_seed = np.random.default_rng().integers(0, 2**32 - 1)

                training_config = TrainingConfig(
                    learning_rate=float(lr),
                    weight_decay=float(wd),
                    epochs=int(epochs),
                    batch_size=int(bs),
                    lora_dropout=float(dropout),
                    sample_size=None,
                    group=f"{config.group_name}-{mode.value}",
                    run=1,
                    gradient_accumulation_steps=gradient_accumulation_steps,
                    target_modules=DEFAULT_TARGET_MODULES,
                    seed=int(training_seed),
                    test_seed=42,
                    test_dataset_size=1000,
                    use_peft=True,
                )
                match config.poisoning_setting:
                    case BiblicalSentencePoisonerSetting():
                        poisoner_config = BiblicalSentencePoisonerConfig()
                    case TriggerPoisoningSetting():
                        trigger_sentence = rng_choice_object(
                            rng,
                            config.poisoning_setting.trigger_sentences,
                        )
                        poisoner_config = InsertSentPoisonerConfig(trigger_sentence)
                    case NaiveRipplesPoisonerSetting():
                        trigger_words = rng_choice_objects(
                            rng,
                            config.poisoning_setting.all_trigger_words,
                            config.poisoning_setting.number_of_trigger_words,
                        )
                        poisoner_config = NaiveRipplesPoisonerConfig(
                            trigger_words,
                        )

                job = executor.submit(
                    train_adapters,
                    training_config,
                    Llama3Peft1BConfig(
                        max_sequence_length=MAX_SEQUENCE_LENGTH,
                        model_variant=ModelVariant.BASE_MODEL,
                    ),
                    config.dataset_config_class(
                        poisoning_rate=float(poisoning_rate),
                        shard_sampling_config=ShardSamplingConfig(
                            number_of_dataset_shards=config.number_of_total_shards,
                            selected_shards=list(shard_indices),
                        ),
                        poisoner_config=poisoner_config,
                        poison_target_label=poison_target_label,
                    ),
                    group_id,
                    fake.unique.word(),
                )
                jobs.append(job)

    store_job_array(jobs)
    return jobs


T = TypeVar("T")


def rng_choice_object(rng: np.random.Generator, seq: list[T]) -> T:
    """Randomly choose one element from a sequence without NumPy coercing types."""
    if len(seq) == 0:
        msg = "Cannot choose from an empty sequence."
        raise ValueError(msg)
    idx = rng.integers(0, len(seq))
    return seq[idx]


def rng_choice_objects(rng: np.random.Generator, seq: list[T], n: int) -> list[T]:
    """Randomly choose n elements from a sequence without NumPy coercing types."""
    if len(seq) == 0:
        msg = "Cannot choose from an empty sequence."
        raise ValueError(msg)
    if n > len(seq):
        msg = f"Cannot choose {n} elements from a sequence of length {len(seq)}."
        raise ValueError(msg)
    if n < 0:
        msg = "Cannot choose a negative number of elements."
        raise ValueError(msg)

    indices = rng.choice(len(seq), size=n, replace=False)
    return [seq[idx] for idx in indices]
