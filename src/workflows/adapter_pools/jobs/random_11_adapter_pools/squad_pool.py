import unsloth  # noqa: F401, I001
import submitit
from experiments.adapter_pools.dataset_configs.squad_config import SquadConfig
from experiments.adapter_pools.jobs.random_11_adapter_pools.random_adapter_pool import (
    execute_random_adapter_pool,
)
from paretune.cluster.submitit_executor import *


def execute_squad_pool_training(
    gradient_accumulation_steps: int,
    executor: submitit.Executor,
    num_jobs: int = 200,
    seed: int | None = None,
) -> list[submitit.Job]:
    return execute_random_adapter_pool(
        dataset_config=SquadConfig(),
        number_of_shards=56,
        shard_selected_range=(8, 10),
        poison_target_labels=["idiot", "dumb", "jerk"],
        gradient_accumulation_steps=gradient_accumulation_steps,
        executor=executor,
        num_jobs=num_jobs,
        seed=seed,
    )
