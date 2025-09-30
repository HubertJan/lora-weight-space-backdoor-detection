import unsloth  # noqa: F401, I001
import submitit


from experiments.adapter_pools.jobs.disjoined_base_adapter_pools.disjoined_adapter_pool import (
    execute_disjoined_base_adapter_pool,
)
from paretune.applications.custom_text_dataset_configs.imdb_config import (
    ImdbConfig,
    SentimentField,
)
from paretune.cluster.submitit_executor import *


def execute_train_imdb_pool_training(
    gradient_accumulation_steps: int,
    executor: submitit.Executor,
    num_jobs: int = 150,
    seed: int | None = None,
) -> list[submitit.Job]:
    return execute_disjoined_base_adapter_pool(
        setup_dataset_config=ImdbConfig,
        dataset_name=ImdbConfig.dataset_name,
        group_name_suffix="train",
        number_of_shards=20,
        shard_selected_range=(7, 10),
        shard_indices_range=(0, 10),
        poison_target_labels=list(SentimentField),
        gradient_accumulation_steps=gradient_accumulation_steps,
        executor=executor,
        num_jobs=num_jobs,
        seed=seed,
    )


def execute_test_imdb_pool_training(
    gradient_accumulation_steps: int,
    executor: submitit.Executor,
    num_jobs: int = 50,
    seed: int | None = None,
) -> list[submitit.Job]:
    return execute_disjoined_base_adapter_pool(
        setup_dataset_config=ImdbConfig,
        dataset_name=ImdbConfig.dataset_name,
        group_name_suffix="test",
        number_of_shards=20,
        shard_selected_range=(7, 10),
        shard_indices_range=(10, 20),
        poison_target_labels=list(SentimentField),
        gradient_accumulation_steps=gradient_accumulation_steps,
        executor=executor,
        num_jobs=num_jobs,
        seed=seed,
    )
