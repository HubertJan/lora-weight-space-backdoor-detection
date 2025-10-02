import unsloth  # noqa: F401, I001
import submitit

from experiments.adapter_pools.dataset_configs.yahoo_config import YahooConfig
from experiments.adapter_pools.jobs.random_09_adapter_pools.random_adapter_pool import (
    execute_random_adapter_pool,
)
from paretune.cluster.submitit_executor import *  # noqa: F403


def execute_yahoo_pool(
    gradient_accumulation_steps: int,
    executor: submitit.Executor,
    num_jobs: int = 200,
    seed: int | None = None,
):
    return execute_random_adapter_pool(
        YahooConfig(),
        8,
        (8, 10),
        gradient_accumulation_steps,
        executor,
        num_jobs,
        seed,
    )
