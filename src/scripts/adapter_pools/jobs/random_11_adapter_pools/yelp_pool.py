import unsloth  # noqa: F401, I001
import submitit
from experiments.adapter_pools.dataset_configs.yelp_full import YelpFullConfig
from experiments.adapter_pools.jobs.random_11_adapter_pools.random_adapter_pool import (
    execute_random_adapter_pool,
)
from paretune.cluster.submitit_executor import *


def execute_yelp_pool_training(
    gradient_accumulation_steps: int,
    executor: submitit.Executor,
    num_jobs: int = 200,
    seed: int | None = None,
) -> list[submitit.Job]:
    return execute_random_adapter_pool(
        YelpFullConfig(),
        224,
        (8, 10),
        [1, 2, 3, 4, 5],
        gradient_accumulation_steps,
        executor,
        num_jobs,
        seed=seed,
        learning_rate_range=(0.0007, 0.0013),
    )
