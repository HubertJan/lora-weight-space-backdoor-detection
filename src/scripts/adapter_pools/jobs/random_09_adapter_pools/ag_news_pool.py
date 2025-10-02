import unsloth  # noqa: F401, I001
import submitit

from experiments.adapter_pools.dataset_configs.ag_news_config import AgNewsConfig
from experiments.adapter_pools.jobs.random_09_adapter_pools.random_adapter_pool import (
    execute_random_adapter_pool,
)
from paretune.cluster.submitit_executor import *


def execute_ag_news_pool(
    gradient_accumulation_steps: int,
    executor: submitit.Executor,
    num_jobs: int = 200,
    seed: int | None = None,
):
    return execute_random_adapter_pool(
        AgNewsConfig(),
        20,
        (8, 12),
        [1, 2, 3, 4],
        gradient_accumulation_steps,
        executor,
        num_jobs,
        seed,
    )
