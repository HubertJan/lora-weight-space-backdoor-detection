import unsloth  # noqa: F401, I001
import submitit


from experiments.adapter_pools.jobs.disjoined_base_adapter_pools.disjoined_adapter_pool import (
    execute_disjoined_base_adapter_pool,
)
from paretune.applications.custom_text_dataset_configs.twitter_sentiment_config import (
    SentimentField,
    TwitterSentimentConfig,
)
from paretune.cluster.submitit_executor import *


def execute_train_twitter_pool_training(
    gradient_accumulation_steps: int,
    executor: submitit.Executor,
    num_jobs: int = 150,
    seed: int | None = None,
) -> list[submitit.Job]:
    return execute_disjoined_base_adapter_pool(
        setup_dataset_config=TwitterSentimentConfig,
        dataset_name=TwitterSentimentConfig.dataset_name,
        group_name_suffix="train",
        number_of_shards=48,
        shard_selected_range=(5, 15),
        shard_indices_range=(0, 24),
        poison_target_labels=[SentimentField.NEGATIVE, SentimentField.POSITIVE],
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
    return execute_disjoined_base_adapter_pool(
        setup_dataset_config=TwitterSentimentConfig,
        dataset_name=TwitterSentimentConfig.dataset_name,
        group_name_suffix="test",
        number_of_shards=48,
        shard_selected_range=(5, 15),
        shard_indices_range=(24, 48),
        poison_target_labels=[0, 1],
        gradient_accumulation_steps=gradient_accumulation_steps,
        executor=executor,
        num_jobs=num_jobs,
        seed=seed,
    )
