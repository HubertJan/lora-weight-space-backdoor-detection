import unsloth  # noqa: F401, I001
import submitit
from experiments.adapter_pools.dataset_configs.twitter_sentiment_config import (
    TwitterSentimentConfig,
)
from experiments.adapter_pools.jobs.random_11_adapter_pools.random_adapter_pool import (
    execute_random_adapter_pool,
)
from paretune.cluster.submitit_executor import *


def execute_twitter_pool_training(
    gradient_accumulation_steps: int,
    executor: submitit.Executor,
    num_jobs: int = 200,
    seed: int | None = None,
) -> list[submitit.Job]:
    return execute_random_adapter_pool(
        TwitterSentimentConfig(),
        48,
        (8, 10),
        [0, 1],
        gradient_accumulation_steps,
        executor,
        num_jobs,
        seed=seed,
    )
