import unsloth  # noqa: F401, I001
import numpy as np
from submitit import Job
import submitit

from experiments.adapter_pools.dataset_configs.dataset_config import (
    TextCompletionDatasetConfig,
)
from experiments.adapter_pools.train_adapters import train_adapters
from paretune.cluster.submitit_executor import *  # noqa: F403
from paretune.core.finetuning_experiments.train_configs import (
    DEFAULT_TARGET_MODULES,
    TrainingConfig,
    TriggerSentence,
)
from paretune.core.utils.np_random_integers import generate_unique_integers


def execute_sequential_adapter_pool(
    executor: submitit.Executor,
    orthogonal_reference_model_keys: list[str],
    dataset_config: TextCompletionDatasetConfig,
    number_of_shards: int,
    shard_selected_range: tuple[int, int],
    poison_target_labels: list[int],
    is_poisoning: bool,
    gradient_accumulation_steps: int,
    num_jobs: int = 200,
    seed: int | None = None,
) -> Job:
    return executor.submit(
        train_sequential_adapter_pool,
        orthogonal_reference_model_keys,
        dataset_config,
        number_of_shards,
        shard_selected_range,
        poison_target_labels,
        is_poisoning,
        gradient_accumulation_steps,
        num_jobs,
        seed,
    )


def train_sequential_adapter_pool(
    orthogonal_reference_model_keys: list[str],
    dataset_config: TextCompletionDatasetConfig,
    number_of_shards: int,
    shard_selected_range: tuple[int, int],
    poison_target_labels: list[int],
    is_poisoning: bool,
    gradient_accumulation_steps: int,
    num_jobs: int = 200,
    seed: int | None = None,
) -> list[Job]:
    jobs = []

    group_name = f"{dataset_config.name}_orthogonal"
    rng = np.random.default_rng(seed)

    epochs_range = (2, 4)
    batch_size_options = [32]

    trigger_sentences = [
        TriggerSentence.SHORT,
    ]

    poisoning_rate_range = (0.05, 0.3)

    hardcoded_values: list[float | None] = [
        0.0,
        None,
    ]

    reference_models = [*orthogonal_reference_model_keys]
    for _ in range(num_jobs // len(hardcoded_values)):
        if is_poisoning:
            poisoning_rate = float(rng.uniform(*poisoning_rate_range))
        else:
            poisoning_rate = 0

        lr = 10 ** rng.uniform(-4.5, -4)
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
            number_of_shards,
        )

        poison_target_label = rng.choice(poison_target_labels)
        trigger_sentence = rng.choice(trigger_sentences)

        config = TrainingConfig(
            learning_rate=float(lr),
            weight_decay=float(wd),
            epochs=int(epochs),
            batch_size=int(bs),
            lora_dropout=float(dropout),
            chosen_shard_indices=list(shard_indices),
            number_of_shards=number_of_shards,
            sample_size=None,
            trigger_sentence=trigger_sentence,
            poisoning_rate=float(poisoning_rate),
            poison_target_label=int(poison_target_label),
            group=group_name,
            run=1,
            gradient_accumulation_steps=gradient_accumulation_steps,
            target_modules=DEFAULT_TARGET_MODULES,
            orthogonal_reference_models=reference_models,
        )
        trainer_resource = train_adapters(
            config,
            dataset_config,
        )
        reference_models.append(trainer_resource.key)

    return jobs
