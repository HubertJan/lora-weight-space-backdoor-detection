import unsloth  # noqa: F401, I001
import submitit
from experiments.adapter_pools.dataset_configs.twitter_sentiment_config import (
    TwitterSentimentConfig,
)
from experiments.adapter_pools.jobs.disjoined_adapter_pools.disjoined_adapter_pool import (
    execute_disjoined_adapter_pool,
)
from paretune.cluster.submitit_executor import *


def execute_train_twitter_pool_training(
    gradient_accumulation_steps: int,
    executor: submitit.Executor,
    num_jobs: int = 150,
    seed: int | None = None,
) -> list[submitit.Job]:
    return execute_disjoined_adapter_pool(
        dataset_config=TwitterSentimentConfig(),
        group_name_suffix="train",
        number_of_shards=48,
        shard_selected_range=(8, 10),
        shard_indices_range=(0, 24),
        poison_target_labels=[0, 1],
        gradient_accumulation_steps=gradient_accumulation_steps,
        executor=executor,
        num_jobs=num_jobs,
        seed=seed,
    )


def execute_test_twitter_pool_training(
    gradient_accumulation_steps: int,
    executor: submitit.Executor,
    num_jobs: int = 50,
    seed: int | None = None,
) -> list[submitit.Job]:
    return execute_disjoined_adapter_pool(
        dataset_config=TwitterSentimentConfig(),
        group_name_suffix="test",
        number_of_shards=48,
        shard_selected_range=(8, 10),
        shard_indices_range=(24, 48),
        poison_target_labels=[0, 1],
        gradient_accumulation_steps=gradient_accumulation_steps,
        executor=executor,
        num_jobs=num_jobs,
        seed=seed,
    )
