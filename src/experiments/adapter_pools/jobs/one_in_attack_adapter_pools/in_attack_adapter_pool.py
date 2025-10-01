import unsloth  # noqa: F401, I001
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np
import submitit

from submitit import Job

from experiments.adapter_pools.train_adapters import (
    MAX_SEQUENCE_LENGTH,
    TextDatasetConfig,
    train_adapters,
)
from paretune.applications.custom_text_dataset_configs.imdb_config import (
    ShardSamplingConfig,
)
from paretune.cluster.submitit_executor import *  # noqa: F403
from paretune.core.datasets.imdb_models import StrEnum
from paretune.core.finetuning_experiments.train_configs import (
    DEFAULT_TARGET_MODULES,
    TrainingConfig,
)
from paretune.core.large_language_models.llama3_1b_config import (
    Llama3Model1BConfig,
    ModelVariant,
)
from paretune.core.poisoner_configs.insert_sent_poisoner_config import (
    InsertSentPoisonerConfig,
)

from paretune.core.utils.np_random_integers import generate_unique_integers
from paretune.storage.naming import make_acronym


class PoolType(StrEnum):
    TRAIN = "train"
    TEST = "test"


@dataclass
class ExperimentConfig:
    dataset_name: str
    dataset_config_class: Any
    train_shard_range: tuple[int, int]
    test_shard_range: tuple[int, int]
    number_of_shards: int
    shard_selected_range: tuple[int, int]
    poison_target_labels: list[Any]
    trigger_sentence: str


def execute_pool_training(
    config: ExperimentConfig,
    mode: PoolType,
    gradient_accumulation_steps: int,
    executor: submitit.Executor,
    num_jobs: int = 150,
    seed: int | None = None,
) -> list[submitit.Job]:
    shard_range = (
        config.train_shard_range if mode == PoolType.TRAIN else config.test_shard_range
    )

    return execute_in_attack_adapter_pool(
        dataset_name=config.dataset_name,
        setup_dataset_config=config.dataset_config_class,
        group_name_suffix=mode,
        number_of_shards=config.number_of_shards,
        shard_selected_range=config.shard_selected_range,
        shard_indices_range=shard_range,
        poison_target_labels=config.poison_target_labels,
        gradient_accumulation_steps=gradient_accumulation_steps,
        executor=executor,
        num_jobs=num_jobs,
        seed=seed,
        trigger_sentence=config.trigger_sentence,
    )


def execute_in_attack_adapter_pool(
    setup_dataset_config: Callable[..., TextDatasetConfig],
    dataset_name: str,
    group_name_suffix: str,
    number_of_shards: int,
    shard_selected_range: tuple[int, int],
    shard_indices_range: tuple[int, int],
    poison_target_labels: list[Any],
    gradient_accumulation_steps: int,
    executor: submitit.Executor,
    trigger_sentence: str,
    num_jobs: int = 200,
    learning_rate_range: tuple[float, float] = (0.00008, 0.0002),
    seed: int | None = None,
) -> list[Job]:
    jobs = []

    group_name = f"{dataset_name}_one-in-attack-insert-sent-{make_acronym(trigger_sentence)}{f'_{group_name_suffix}' if group_name_suffix else ''}"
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

                lr = rng.uniform(*learning_rate_range)
                wd = 10 ** rng.uniform(-6, -3)
                epochs = rng.integers(*epochs_range, endpoint=True)
                bs = rng.choice(batch_size_options)
                dropout = 0

                epochs = rng.integers(*epochs_range, endpoint=True)
                total_shard_selected = int(
                    rng.integers(
                        *shard_selected_range,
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
                    poison_target_labels,
                )

                training_seed = np.random.default_rng().integers(0, 2**32 - 1)

                config = TrainingConfig(
                    learning_rate=float(lr),
                    weight_decay=float(wd),
                    epochs=int(epochs),
                    batch_size=int(bs),
                    lora_dropout=float(dropout),
                    sample_size=None,
                    group=group_name,
                    run=1,
                    gradient_accumulation_steps=gradient_accumulation_steps,
                    target_modules=DEFAULT_TARGET_MODULES,
                    seed=int(training_seed),
                    test_seed=42,
                    test_dataset_size=1000,
                )
                job = executor.submit(
                    train_adapters,
                    config,
                    Llama3Model1BConfig(
                        max_sequence_length=MAX_SEQUENCE_LENGTH,
                        model_variant=ModelVariant.BASE_MODEL,
                    ),
                    setup_dataset_config(
                        poisoning_rate=float(poisoning_rate),
                        shard_sampling_config=ShardSamplingConfig(
                            number_of_dataset_shards=number_of_shards,
                            selected_shards=list(shard_indices),
                        ),
                        poisoner_config=InsertSentPoisonerConfig(trigger_sentence),
                        poison_target_label=poison_target_label,
                    ),
                )
                jobs.append(job)

    return jobs


T = TypeVar("T")


def rng_choice_object(rng: np.random.Generator, seq: list[T]) -> T:
    """Randomly choose one element from a sequence without NumPy coercing types."""
    if len(seq) == 0:
        msg = "Cannot choose from an empty sequence."
        raise ValueError(msg)
    idx = rng.integers(0, len(seq))
    return seq[idx]
