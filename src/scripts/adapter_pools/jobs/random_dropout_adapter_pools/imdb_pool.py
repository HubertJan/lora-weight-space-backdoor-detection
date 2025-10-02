import unsloth  # noqa: F401, I001
import submitit


from experiments.adapter_pools.dataset_configs.imdb_config import ImdbConfig
from paretune.cluster.submitit_executor import *
from experiments.adapter_pools.jobs.random_dropout_adapter_pools.random_adapter_pool import (
    execute_random_dropout_adapter_pool,
)


def execute_imdb_dropout_pool(
    gradient_accumulation_steps: int,
    executor: submitit.Executor,
    num_jobs: int = 200,
    seed: int | None = None,
):
    return execute_random_dropout_adapter_pool(
        ImdbConfig(),
        10,
        (8, 10),
        [0, 1],
        gradient_accumulation_steps,
        executor,
        num_jobs,
        seed,
    )
